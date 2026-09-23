import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

STICKS = np.array([22, 24, 14, 4, 2, 0, 10, 20, 12])
CANDS = np.array([[k % 8, int(k >= 8)] for k in range(16)] + [[8, 0], [8, 1]] + [[k, 2] for k in range(9)])
NEUTRAL = 8
WATER, TEXT = 0, 2
MOTION = 0.267
UNTRIED = 3.0
SIM, JOIN, LOST, KAPPA, STALL, SEARCH, TRIES = 0.5, 0.6, 80, 8.0, 30, 100, 20
MOVE = np.array([0.01, 0.8, 0.14, 0.035, 0.01, 0.005])


def encode(um, us):
    u = np.zeros((len(CANDS), 33))
    for k, (s, a) in enumerate(CANDS):
        cell = STICKS[s]
        u[k, cell], u[k, 25], u[k, 26] = 1, cell % 5 - 2, cell // 5 - 2
        u[k, 27:29] = (0.3, 1) if a == 1 else (0, 0)
    return (u - um) / us


def pooled(patches, cls, hw, grid=(3, 4)):
    g = patches.float().view(len(patches), hw[0] // 16, hw[1] // 16, -1).permute(0, 3, 1, 2)
    return torch.cat([cls.float(), F.adaptive_avg_pool2d(g, grid).flatten(1)], 1)


def place(patches, hw, keep):
    return patches.float().view(len(patches), hw[0] // 16, hw[1] // 16, -1)[:, keep].mean(1)


def bilinear(z, UD, b, inter=None):
    zi = z if inter is None else z[:, inter]
    U, dz, du = UD[:16], z.shape[1], UD.shape[1]
    q = b[0] + (z @ b[1:1 + dz])[:, None] + (U @ b[1 + dz:1 + dz + du])[None] + (zi @ b[1 + dz + du:].view(zi.shape[1], du)) @ U.T
    return torch.cat([q, q.min(1, keepdim=True).values.expand(len(z), len(UD) - q.shape[1])], 1)


class QNet(torch.nn.Module):
    def __init__(self, nin, heads=3, nact=16, hid=128):
        super().__init__()
        self.inp = torch.nn.Linear(nin + nact, hid)
        self.gru = torch.nn.GRU(hid, hid, batch_first=False)
        self.out = torch.nn.Linear(hid, heads * nact)
        self.heads, self.nact = heads, nact

    def forward(self, x, prev, h=None):
        a = F.one_hot(prev.clamp(max=self.nact), self.nact + 1)[..., :self.nact].float()
        y, h = self.gru(torch.relu(self.inp(torch.cat([x, a], -1))), h)
        lg = self.out(y).unflatten(-1, (self.heads, self.nact))
        return torch.cat([lg, lg.mean(-1, keepdim=True).expand(*lg.shape[:-1], len(CANDS) - self.nact)], -1), h


def centred(lg, j, tau):
    return (lg[..., j, :] - lg[..., j, :].mean(-1, keepdim=True)) / tau[j]


class Body:
    def __init__(self, path, device):
        self.path, self.dev, self.stamp = Path(path), torch.device(device), {}
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.dev)
        self.t = t
        m = torch.load(self.path / "map7.pt", weights_only=False, map_location="cpu")
        self.UD = t(encode(np.asarray(m["um"]), np.asarray(m["us"])))
        c = torch.load(self.path / "castle.pt", weights_only=False, map_location="cpu")
        self.fm, self.fs, self.head = t(c["fm"]), t(c["fs"]), t(c["head"])
        self.b, self.b_shuffle = t(c["b"]), t(c["b_shuffle"])
        self.inter, self.spread = list(c["inter"]), float(c["spread"])
        d = torch.load(self.path / "detectors.pt", weights_only=False, map_location="cpu")
        self.dm, self.ds, self.dW = t(d["m"]), t(d["s"]), t(d["W"])
        q = torch.load(self.path / "critic.pt", weights_only=False, map_location="cpu")
        self.load_critic()
        certs = {p.stem: torch.load(p, weights_only=False, map_location="cpu") for p in sorted((self.path / "certs").glob("*.pt"))}
        self.certs = {k: (t(v["w"]), float(v["b"]), t(v["mu"]), t(v["sd"])) for k, v in certs.items()}
        self.motion = float(json.loads((self.path / "motion.json").read_text())["still"]) if (self.path / "motion.json").exists() else MOTION
        self.keep = torch.as_tensor(~np.load(self.path / "hud_mask.npy"), device=self.dev)
        self.nouns, self.plan, self.routes = {}, {"scenes": []}, None
        self.refresh()

    def load_critic(self):
        p = self.path / "critic.pt"
        q = torch.load(p, weights_only=False, map_location="cpu")
        self.stamp["critic"] = p.stat().st_mtime_ns
        t = self.t
        self.mu, self.sd, self.tau = t(q["mu"]), t(q["sd"]), [float(v) for v in q["tau"]]
        nact = q.get("nact", 16)
        self.critic = QNet(q["nin"], len(q["net"]["out.bias"]) // nact, nact).to(self.dev).eval()
        self.critic.load_state_dict(q["net"])
        self.beta, self.gamma, self.weights = q.get("beta"), q.get("gamma", 0.97), q.get("weights")
        if self.beta is not None and not isinstance(self.beta, dict):
            self.beta = {"": float(self.beta)}
        self.pca = (t(q["pca"]["m"]), t(q["pca"]["w"])) if "pca" in q else None
        self.memory = None
        if "episodic" in q:
            from couch.agent.learn import episodic
            self.memory = episodic(q["episodic"], self.dev, sample=1)[0]
        self.optimism = q.get("optimism")

    def critic_input(self, x, f):
        if self.pca is not None:
            x = torch.cat([x, (f - self.pca[0]) @ self.pca[1]], 1)
        return (x - self.mu) / self.sd

    def refresh(self):
        changed = False
        if (self.path / "critic.pt").stat().st_mtime_ns != self.stamp.get("critic"):
            self.load_critic()
            changed = True
        for p in sorted((self.path / "nouns").glob("*.pt")):
            s = p.stat().st_mtime_ns
            if self.stamp.get(p.stem) != s:
                v = torch.load(p, weights_only=False, map_location="cpu")
                self.nouns[p.stem] = {k: self.t(v[k]) for k in ("fm", "fs", "head", "ym", "ys", "b", "bs")} | {"spread": float(v["spread"]), "text": v.get("text", p.stem)}
                self.stamp[p.stem], changed = s, True
        p = self.path / "plan.json"
        if p.exists() and self.stamp.get("plan.json") != p.stat().st_mtime_ns:
            self.plan, self.stamp["plan.json"], changed = json.loads(p.read_text()), p.stat().st_mtime_ns, True
        p = self.path / "routes.pt"
        if p.exists() and self.stamp.get("routes") != p.stat().st_mtime_ns:
            r = torch.load(p, weights_only=False, map_location="cpu")
            self.routes = {"mean": np.asarray(r["mean"], np.float32), "g": [np.asarray(v, np.float32) for v in r["g"]], "pick": [np.asarray(v, np.int64) for v in r["pick"]], "w": np.asarray(r["w"], np.float64), "version": int(r.get("version", 0))}
            self.stamp["routes"], changed = p.stat().st_mtime_ns, True
        return changed

    def state(self, f, shuffle=False):
        zh = ((f - self.fm) / self.fs) @ self.head
        e = torch.cat([(f - self.dm) / self.ds, torch.ones(len(f), 1, device=self.dev)], 1) @ self.dW
        r6 = bilinear(zh, self.UD, self.b_shuffle if shuffle else self.b, self.inter)
        return torch.cat([zh, e, r6[:, :16]], 1), r6

    def cert(self, name, f):
        w, b, mu, sd = self.certs[name]
        return (((f[:, :768] - mu) / sd) @ w + b) > 0

    def noun(self, name, f):
        v = self.nouns[name]
        return torch.cat([(f - v["fm"]) / v["fs"], torch.ones(len(f), 1, device=self.dev)], 1) @ v["head"]


class Pursuit:
    def __init__(self, body, n, seed, lam=1.0, eps=0.1, shuffle=False, ban=5.0, explore=0.0, follow=1.0, frontier=None):
        self.body, self.n, self.lam, self.eps, self.shuffle, self.ban, self.explore, self.follow = body, n, lam, eps, shuffle, ban, explore, follow
        self.frontier = explore if frontier is None else frontier
        self.route, self.ptr, self.lost, self.sim, self.walked = np.full(n, -1), np.zeros(n, int), np.zeros(n, int), np.zeros(n, np.float32), np.zeros(n, bool)
        self.belief, self.stall, self.tries, self.version = [None] * n, np.zeros(n, int), np.zeros(n, int), None
        self.front, self.routed, self.pressed = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
        self.hold = np.zeros(n, int)
        dev = body.dev
        self.seed = seed
        self.rngs = [np.random.default_rng([seed, i, 0]) for i in range(n)]
        self.episodes = np.zeros(n, int)
        self.h = torch.zeros(1, n, 128, device=dev)
        self.prev = torch.zeros(n, dtype=torch.long, device=dev)
        self.pick = np.zeros(n, int)
        self.since = np.full(n, 10)
        self.banned = np.full(n, -1)
        self.ban_left = np.zeros(n, int)
        self.anchor = None
        self.runs = {k: torch.zeros(n, device=dev) for k in body.certs}
        self.latched = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in self.runs}
        self.text = torch.zeros(n, dtype=torch.bool, device=dev)
        self.water = torch.zeros(n, dtype=torch.bool, device=dev)
        self.scene = [""] * n
        self.target = [""] * n
        self.lives = None
        if (body.path / "hud.npz").exists():
            from couch.agent.hud import Counter
            self.lives = Counter(body.path / "hud.npz", n)

    def reset(self, done):
        if not done.any():
            return
        d = torch.as_tensor(done, device=self.body.dev)
        self.h[:, d] = 0
        self.prev[d] = 0
        for i in np.flatnonzero(done):
            self.episodes[i] += 1
            self.rngs[i] = np.random.default_rng([self.seed, i, self.episodes[i]])
            self.scene[i] = self.target[i] = ""
            if self.lives is not None:
                self.lives.reset(i)
        self.pick[done], self.since[done], self.banned[done], self.ban_left[done], self.hold[done] = 0, 10, -1, 0, 0
        self.route[done], self.ptr[done], self.lost[done], self.walked[done], self.tries[done] = -1, 0, 0, False, 0
        self.front[done], self.routed[done], self.pressed[done] = False, False, False
        for k in self.runs:
            self.runs[k][d], self.latched[k][d] = 0, False

    def ignored(self, hazard):
        return np.array([hazard in next((s.get("ignore", []) for s in self.body.plan["scenes"] if s["name"] == sc), []) for sc in self.scene])

    def locate(self, g, live):
        R, adv = self.body.routes, np.zeros(self.n, bool)
        if R is not None and R["version"] != self.version:
            self.version = R["version"]
            self.route[:], self.walked[:], self.tries[:] = -1, False, 0
        on = np.flatnonzero(live & (self.route >= 0))
        if R is None or g is None or not len(on):
            return adv
        x = g[on].float().cpu().numpy() - R["mean"]
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
        for i, xi in zip(on, x):
            r = self.route[i]
            s = R["g"][r] @ xi
            b = np.convolve(np.r_[self.belief[i], np.zeros(len(MOVE))], MOVE)[1:len(s) + 1]
            b *= np.exp(KAPPA * (s - s.max()))
            self.belief[i] = b / b.sum()
            k = int(self.belief[i].argmax())
            self.sim[i] = s[k]
            self.lost[i] = self.lost[i] + 1 if s[k] < SIM else 0
            adv[i] = k > self.ptr[i] and s[k] >= SIM
            self.ptr[i] = k if adv[i] else self.ptr[i]
            self.stall[i] = 0 if adv[i] else self.stall[i] + 1
            if self.ptr[i] >= len(s) - 2 or self.lost[i] > LOST or self.stall[i] > STALL + SEARCH:
                self.front[i] = self.ptr[i] >= len(s) - 2 or self.stall[i] > STALL + SEARCH
                self.route[i], adv[i] = -1, False
        return adv

    @torch.no_grad()
    def act(self, f, live, frames=None, g=None):
        b = self.body
        x, r6 = b.state(f, self.shuffle)
        text = torch.sigmoid(x[:, 64 + TEXT]) > .9
        water = b.cert("water", f) if "water" in b.certs else torch.sigmoid(x[:, 64 + WATER]) > .9
        water &= ~torch.as_tensor(self.ignored("water"), device=b.dev)
        event = ((text & ~self.text) | (water & ~self.water)).cpu().numpy()
        self.text, self.water = text, water
        pool = f[:, 768:]
        if self.anchor is None:
            self.anchor = pool.clone()
        motion = ((pool - self.anchor).norm(dim=1) / self.anchor.norm(dim=1).clamp(min=1e-6)).cpu().numpy()
        blocked = live & (CANDS[self.pick, 0] != NEUTRAL) & (self.since >= 6) & (motion < 0.6 * b.motion) & ~text.cpu().numpy()
        adv = self.locate(g, live)
        steady = (self.route >= 0) & (self.lost == 0) & (self.stall < STALL) & self.routed
        decide = live & (((self.since >= 10) & ~steady) | event | blocked | adv)
        why = np.where(blocked, 2, np.where(event, 1, np.where(adv, 4, 0)))
        for i in np.flatnonzero(decide & blocked):
            self.banned[i], self.ban_left[i] = CANDS[self.pick[i], 0], 3
        info = {"x": x, "decide": decide, "why": why, "motion": motion}
        if decide.any():
            dm = torch.as_tensor(decide, device=b.dev)
            lg, h = b.critic(b.critic_input(x, f)[None], self.prev[None], self.h)
            lg = lg[0]
            if b.beta is None:
                critic = self.lam * centred(lg, 2, b.tau) - centred(lg, 0, b.tau)
            else:
                from couch.agent.learn import advantage
                critic = advantage(lg, 1.0, b.gamma, b.weights) * self.body.t([b.beta.get(sc, b.beta[""]) for sc in self.scene])[:, None]
            logits = (r6 - r6.max(-1, keepdim=True).values) / (0.2 * b.spread) + critic
            if self.lives is not None and frames is not None:
                for i in np.flatnonzero(decide):
                    if self.lives(i, frames[i]):
                        for k in self.runs:
                            self.runs[k][i], self.latched[k][i] = 0, False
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
            Q = {k: bilinear(Z[k], b.UD, b.nouns[k][key]) for k in used}
            U = {k: torch.softmax((Z[k] * b.nouns[k]["ys"] + b.nouns[k]["ym"])[:, 4:], 1)[:, 2].cpu().numpy() for k in used}
            chosen = np.full(self.n, "", object)
            deepest = b.plan["scenes"][0]["name"] if b.plan["scenes"] else None
            for i in np.flatnonzero(decide):
                for name, when, nouns in plan:
                    if when is None or (when in latched and latched[when][i]):
                        self.scene[i], self.target[i] = name, ""
                        for j, k in enumerate(nouns):
                            if j == 0 or U[k][i] < .5:
                                chosen[i] = self.target[i] = k
                        break
            critic = critic if (b.plan.get("critic_in_scenes") or b.beta is not None) else 0
            for k in used:
                m = torch.as_tensor(chosen == k, device=b.dev)
                if m.any():
                    steer = (Q[k] - Q[k].max(1, keepdim=True).values) / (0.2 * b.nouns[k]["spread"]) + critic
                    logits = torch.where(m[:, None], steer, logits)
            if b.memory is not None:
                from couch.agent.learn import recall
                deep = torch.as_tensor([sc == deepest for sc in self.scene], device=b.dev)
                e = F.normalize((f - b.pca[0]) @ b.pca[1], dim=1).half()
                q = recall(e, b.memory, optimism=b.optimism)
                ec = torch.cat([q - q.mean(1, keepdim=True), q.new_zeros(len(q), len(CANDS) - q.shape[1])], 1)
                logits = logits + b.beta["episodic"] * ec * deep[:, None]
            logits[:, 18:] -= UNTRIED
            logits = torch.where(text[:, None], centred(lg, 1, b.tau), logits)
            R = b.routes
            for i in np.flatnonzero(decide):
                if self.scene[i] != deepest:
                    self.route[i], self.walked[i], self.tries[i], self.front[i] = -1, False, 0, False
                elif self.route[i] < 0 and not self.walked[i]:
                    if self.tries[i] == 0 and not (R is not None and g is not None and self.rngs[i].random() < self.follow):
                        self.walked[i] = True
                        continue
                    self.tries[i] += 1
                    self.walked[i] = self.tries[i] > TRIES
                    r = self.rngs[i].choice(len(R["w"]), p=R["w"] / R["w"].sum())
                    xi = g[i].float().cpu().numpy() - R["mean"]
                    sj = R["g"][r] @ (xi / (np.linalg.norm(xi) + 1e-6))
                    k = int(sj.argmax())
                    if sj[k] >= JOIN:
                        self.route[i], self.ptr[i], self.lost[i], self.stall[i], self.walked[i] = r, k, 0, 0, True
                        self.belief[i] = np.eye(1, len(sj), k)[0]
            banned = torch.as_tensor((CANDS[None, :, 0] == self.banned[:, None]) & (self.ban_left[:, None] > 0), device=b.dev)
            logits = logits - self.ban * banned
            probs = (torch.softmax(logits, 1) * (1 - self.eps) + self.eps / len(CANDS)).cpu().numpy().astype(np.float64)
            new = self.pick.copy()
            tx = text.cpu().numpy()
            for i in np.flatnonzero(decide):
                rng, free = self.rngs[i], self.scene[i] == deepest and not tx[i] and not blocked[i]
                if free and self.route[i] >= 0 and self.lost[i] == 0 and self.stall[i] < STALL:
                    rp = R["pick"][self.route[i]][self.ptr[i]]
                    if not (self.ban_left[i] > 0 and CANDS[rp, 0] == self.banned[i]):
                        new[i], why[i], self.hold[i], self.routed[i] = rp, 4, 0, True
                        continue
                self.routed[i] = False
                if self.hold[i] > 0 and free:
                    self.hold[i] -= 1
                    why[i] = 3
                    continue
                self.hold[i] = 0
                new[i] = rng.choice(len(CANDS), p=probs[i] / probs[i].sum())
                if free and rng.random() < (self.frontier if (self.front[i] and self.route[i] < 0) or (self.route[i] >= 0 and self.stall[i] >= STALL) else self.explore):
                    new[i], self.hold[i], why[i] = rng.integers(16), min(int(rng.zipf(1.6)), 10), 3
            self.ban_left[decide] = np.maximum(self.ban_left[decide] - 1, 0)
            self.pick = np.where(decide, new, self.pick)
            nt = torch.as_tensor(new, device=b.dev)
            self.prev = torch.where(dm, nt, self.prev)
            self.h = torch.where(dm[None, :, None], h, self.h)
            self.anchor = torch.where(dm[:, None], pool, self.anchor)
            self.since[decide] = 0
            info |= {"logits": logits, "pick": new, "probs": probs, "route": self.route.copy(), "ptr": self.ptr.copy(), "sim": self.sim.copy(), "rv": R["version"] if R is not None else 0}
        pad = np.zeros((self.n, 4), np.int64)
        pad[:, 0] = STICKS[CANDS[self.pick, 0]]
        btn = CANDS[self.pick, 1]
        tap = (btn > 0) & (self.since < 3) & ~((self.since == 0) & self.pressed)
        pad[np.flatnonzero(tap), btn[tap]] = 1
        self.pressed = tap
        self.since += 1
        return pad, info
