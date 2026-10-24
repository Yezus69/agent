import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.agent.policy import PRIOR, Pad, Policy, cem, explore
from couch.agent.wm import FACT, NEUTRAL, Feed, Model, blocks, padvec

COUNTERS = ("coins", "stars", "lives", "health")
ERRCTX = 32


def tensors(x, dev):
    if isinstance(x, dict):
        return {k: tensors(v, dev) for k, v in x.items()}
    return torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x).to(dev, non_blocking=True)


class Learner:
    def __init__(self, model, sampler=None, device="cuda", batch=32, seq=50, lr=1e-4, wd=1e-3, clip=1.0, warm=1000, policy=None, plr=3e-4, every=50, states=64, plan=(128, 16, 4), horizons=(10, 20)):
        self.dev = torch.device(device)
        self.model, self.sampler, self.batch, self.seq, self.clip, self.warm, self.lr = model.to(self.dev), sampler, batch, seq, clip, warm, lr
        self.every, self.states, self.plan, self.horizons = every, states, plan, horizons
        self.policy = (policy or Policy(model.d, model.k, goal=model.d - model.v)).to(self.dev)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        self.popt = torch.optim.AdamW(self.policy.parameters(), lr=plr, weight_decay=wd)
        self.n, self.q, self.hitp, self.prior = 0, None, {"a": -4.0, "b": 1.0, "level": 0.5}, PRIOR.clone().to(self.dev)
        self.amp = lambda: torch.autocast(self.dev.type, torch.bfloat16, enabled=self.dev.type == "cuda")

    def update(self, bt):
        bt = tensors(bt, self.dev)
        self.model.train()
        for g in self.opt.param_groups:
            g["lr"] = self.lr * min(1.0, (self.n + 1) / self.warm)
        with self.amp():
            o = self.model.loss(bt["tokens"], bt["pad"].long(), bt.get("cam"), bt.get("evb"), bt.get("term"))
        self.opt.zero_grad(set_to_none=True)
        o["loss"].backward()
        o["gnorm"] = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.opt.step()
        self.n += 1
        with torch.no_grad():
            self.prior.mul_(0.99).add_(0.01 * padvec(bt["pad"]).flatten(0, -2).mean(0))
        rate = o.pop("ev_rate", None)
        m = dict(zip(o, torch.stack([v.detach().float() for v in o.values()]).tolist()))
        if rate is not None:
            m["ev_rate"] = [round(x, 5) for x in rate.tolist()]
        if self.every and self.n % self.every == 0 and self.model.k == 1:
            m |= self.teach(bt)
        return m

    @torch.no_grad()
    def targets(self, z, pad, b, t, h):
        md = self.model
        P = md.ctx
        i = torch.arange(P, device=z.device)
        zc = z[b[:, None], t[:, None] - P + 1 + i]
        ac = padvec(pad[b[:, None], t[:, None] - P + 1 + i])
        g = md.moment(z[b[:, None], (t + h)[:, None] + torch.tensor([-20, -10, 0, 10, 20], device=z.device)])
        S, E, it = self.plan
        best = torch.zeros(len(b), 9, dtype=torch.long, device=z.device)
        for hh in h.unique().tolist():
            j = (h == hh).nonzero().flatten()
            plan, _, _ = cem(md, zc[j], ac[j], g[j], hh, 1, S=S, E=E, iters=it, prior=self.prior, space=md.place)
            best[j] = plan[:, 0]
        return z[b, t], g, best

    def teach(self, bt):
        md = self.model
        md.eval()
        with self.amp(), torch.no_grad():
            z = md.encode(bt["tokens"]).float()
        B, T = z.shape[:2]
        hmax = max(self.horizons) + 20
        if T - 1 - hmax < md.ctx - 1:
            md.train()
            return {}
        b = torch.randint(0, B, (self.states,), device=z.device)
        t = torch.randint(md.ctx - 1, T - hmax, (self.states,), device=z.device)
        h = torch.tensor(self.horizons, device=z.device)[torch.randint(0, len(self.horizons), (self.states,), device=z.device)]
        with self.amp():
            zt, g, best = self.targets(z, bt["pad"].long(), b, t, h)
        md.train()
        l = self.distill(zt, g, h, best[:, None])
        with torch.no_grad():
            mode = Pad(self.policy(zt, g, h)[:, 0]).mode()
            lp = bt["pad"].long()[b, t]
        return {"distill": l, "pol_stick": float((mode[:, 0] == best[:, 0]).float().mean()), "pol_btn": float((mode[:, 1:] == best[:, 1:]).float().mean()),
                "plan_vs_logged_stick": float((best[:, 0] == lp[:, 0]).float().mean())}

    @torch.no_grad()
    def calibrate(self, bt, near=2, far=150, steps=300):
        self.model.eval()
        with self.amp():
            z = self.model.place(self.model.encode(tensors(bt["tokens"], self.dev))).float()
        B, T = z.shape[:2]
        t = torch.randint(0, T - far, (4096,), device=z.device)
        b = torch.randint(0, B, (4096,), device=z.device)
        dp = (z[b, t] - z[b, t + torch.randint(1, near + 1, t.shape, device=z.device)]).pow(2).mean(-1)
        dn = torch.cat([(z[b, t] - z[b, t + far]).pow(2).mean(-1), (z[b, t] - z[(b + 1) % B, t]).pow(2).mean(-1)])
        d, y = torch.cat([dp, dn]), torch.cat([torch.ones_like(dp), torch.zeros_like(dn)])
        w = torch.tensor([self.hitp["a"], self.hitp["b"]], device=z.device, requires_grad=True)
        with torch.enable_grad():
            opt = torch.optim.Adam([w], lr=0.05)
            for _ in range(steps):
                l = F.binary_cross_entropy_with_logits(w[0] * d + w[1], y)
                opt.zero_grad()
                l.backward()
                opt.step()
        p = torch.sigmoid(w[0] * d + w[1]).detach()
        o = p.argsort(descending=True)
        tp = y[o].cumsum(0)
        f1 = 2 * tp / (torch.arange(1, len(y) + 1, device=y.device) + y.sum())
        self.hitp = {"a": float(w[0]), "b": float(w[1]), "level": float(p[o][f1.argmax()]), "f1": float(f1.max()), "near": near, "far": far}
        return self.hitp

    def distill(self, z, g, left, plan):
        self.policy.train()
        with self.amp():
            lg = self.policy(z, g, left)
        l = self.policy.loss(lg, plan)
        self.popt.zero_grad(set_to_none=True)
        l.backward()
        self.popt.step()
        return float(l.detach())

    def step(self):
        if self.q is None:
            self.q = self.sampler.stream(self.batch, self.seq) if hasattr(self.sampler, "stream") else None
        bt = self.q.get() if self.q is not None else self.sampler.sample(self.batch, self.seq)
        return None if bt is None else self.update(bt)

    def state_dict(self):
        cur = self.sampler.state_dict() if hasattr(self.sampler, "state_dict") else getattr(self.sampler, "cursor", None)
        return {"cfg": self.model.cfg, "pcfg": self.policy.cfg, "model": self.model.state_dict(), "policy": self.policy.state_dict(), "opt": self.opt.state_dict(), "popt": self.popt.state_dict(),
                "step": self.n, "cursor": cur, "hit": dict(self.hitp), "prior": self.prior.cpu()}

    def load_state_dict(self, st):
        self.model.load_state_dict(st["model"])
        self.policy.load_state_dict(st["policy"])
        if "opt" in st:
            self.opt.load_state_dict(st["opt"])
            self.popt.load_state_dict(st["popt"])
        self.n, self.hitp = st.get("step", 0), dict(st.get("hit", self.hitp))
        self.prior = st.get("prior", self.prior).to(self.dev)
        cur = st.get("cursor")
        if cur is not None and self.sampler is not None:
            if hasattr(self.sampler, "load_state_dict"):
                self.sampler.load_state_dict(cur)
            else:
                self.sampler.cursor = cur

    def save(self, path):
        tmp = Path(str(path) + ".tmp")
        torch.save(self.state_dict(), tmp)
        tmp.replace(path)

    @classmethod
    def build(cls, st, sampler=None, device="cuda", **kw):
        m, p = Model(**st["cfg"]), Policy(**st["pcfg"])
        lr = cls(m, sampler, device, policy=p, **kw)
        lr.load_state_dict(st)
        return lr


class Agent:
    def __init__(self, model, policy, n, device, st=None, plan=False):
        self.dev = torch.device(device)
        self.model, self.policy = model.to(self.dev).eval(), policy.to(self.dev).eval()
        self.n, self.ckpt, self.plan, self.lock = n, st, plan, threading.Lock()
        st = st or {}
        self.hitp, self.prior = dict(st.get("hit", {"a": -4.0, "b": 1.0, "level": 0.5})), st.get("prior", PRIOR).to(self.dev)
        self.level = float(self.hitp["level"])
        self.z = torch.zeros(n, model.ctx, model.d, device=self.dev)
        self.a = torch.tensor(NEUTRAL, device=self.dev).repeat(n, model.ctx, 1)
        self.len = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.learner, self.thread, self.alive, self.info, self.llock = None, None, False, {}, threading.Lock()
        self.err, self.moment, self.train_device = np.full(n, np.nan, np.float32), (-20, -10, 0, 10, 20), "cuda:1"
        self.amp = lambda: torch.autocast(self.dev.type, torch.bfloat16, enabled=self.dev.type == "cuda")

    @torch.no_grad()
    def observe(self, tok, thumb, hud, pad, first):
        tok, pad, first = (torch.as_tensor(np.asarray(x)).to(self.dev) for x in (tok, pad, first))
        nt = torch.tensor(NEUTRAL, device=self.dev)
        with self.lock, self.amp():
            first = first.bool()
            self.len = torch.where(first, 0, self.len)
            self.a = torch.where(first[:, None, None], nt, self.a)
            self.a = torch.cat([self.a[:, 1:], torch.where(first[:, None], nt, pad.long())[:, None]], 1)
            z = self.model.encode(tok).float()
            if self.model.k == 1:
                zp = self.model.predict(self.z[:, -ERRCTX:], padvec(self.a[:, -ERRCTX:]))[:, -1].float()
                e = (self.model.place(zp) - self.model.place(z)).pow(2).mean(-1)
                self.err = torch.where(first | (self.len == 0), float("nan"), e).cpu().numpy().astype(np.float32)
            self.z = torch.cat([self.z[:, 1:], z[:, None]], 1)
            self.len = (self.len + 1).clamp(max=self.model.ctx)
            h = {"z": self.z.clone(), "a": self.a.clone(), "len": self.len.clone()}
        return h, z

    @torch.no_grad()
    def encode_goal(self, tok, thumb=None, hud=None):
        tok = torch.as_tensor(np.asarray(tok)).to(self.dev)
        with self.lock, self.amp():
            z = self.model.encode(tok if tok.dim() == 5 else tok[:, None])
            return self.model.moment(z)

    @torch.no_grad()
    def act(self, h, z, goal, left, horizon=20):
        goal, left = torch.as_tensor(np.asarray(goal)).to(self.dev).float(), torch.as_tensor(np.asarray(left)).to(self.dev).long()
        has = left > 0
        with self.lock, self.amp():
            if self.plan:
                k = self.model.k
                zc = h["z"][:, k - 1::k]
                ac = blocks(h["a"][:, k:], k)
                ac = torch.cat([ac, torch.zeros_like(ac[:, :1])], 1)
                d = Pad.from_probs(cem(self.model, zc, ac, goal, max(1, horizon // k), k, prior=self.prior, space=self.model.place)[1])
            else:
                d = Pad(self.policy(z, goal, left)[:, 0])
        return explore(d, ~has, self.prior)

    @torch.no_grad()
    def hit(self, h, z, goal):
        d = (self.model.place(z.float()) - torch.as_tensor(np.asarray(goal)).to(self.dev).float()).pow(2).mean(-1)
        return torch.sigmoid(self.hitp["a"] * d + self.hitp["b"])

    def state_dict(self):
        if self.learner is not None:
            with self.llock:
                return self.learner.state_dict()
        if self.ckpt is not None:
            return self.ckpt
        return {"cfg": self.model.cfg, "pcfg": self.policy.cfg, "model": self.model.state_dict(), "policy": self.policy.state_dict(), "step": 0, "hit": self.hitp, "prior": self.prior.cpu()}

    def load_state_dict(self, st):
        with self.lock:
            self.model.load_state_dict(st["model"])
            self.policy.load_state_dict(st["policy"])
            self.hitp, self.prior = dict(st.get("hit", self.hitp)), st.get("prior", self.prior).to(self.dev)
            self.level, self.ckpt = float(self.hitp["level"]), st

    def save(self, path):
        tmp = Path(str(path) + ".tmp")
        torch.save(self.state_dict(), tmp)
        tmp.replace(path)

    def start(self, archive=None, device=None, sync=50, **kw):
        if archive is None:
            from couch.agent.archive import Archive, stores
            archive = Feed(Archive(stores()), self.model.ctx)
        self.learner = Learner.build(self.state_dict(), archive, device or self.train_device, **kw)
        self.alive = True
        self.thread = threading.Thread(target=self.loop, args=(sync,), daemon=True)
        self.thread.start()

    def loop(self, sync):
        try:
            while self.alive:
                with self.llock:
                    m = self.learner.step()
                if m is None:
                    time.sleep(1.0)
                    continue
                self.info = m | {"step": self.learner.n}
                if self.learner.n % sync == 0:
                    self.pull()
        except Exception as e:
            self.info = dict(self.info, error=repr(e))
            self.alive = False

    def pull(self):
        with self.llock:
            ms = {k: v.to(self.dev, copy=True) for k, v in self.learner.model.state_dict().items()}
            ps = {k: v.to(self.dev, copy=True) for k, v in self.learner.policy.state_dict().items()}
            hp, pr = dict(self.learner.hitp), self.learner.prior.to(self.dev, copy=True)
        with self.lock:
            self.model.load_state_dict(ms)
            self.policy.load_state_dict(ps)
            self.hitp, self.level, self.prior = hp, float(hp["level"]), pr

    def stop(self):
        self.alive = False
        if self.thread is not None:
            self.thread.join(timeout=60)

    def stats(self):
        return dict(self.info, level=self.level, running=self.alive, err=self.err.copy())


def load(path="init", n=1, factors=FACT, device="cuda", plan=False, train_device="cuda:1", **cfg):
    if tuple(factors) != FACT:
        raise ValueError(f"the JEPA pad layout is {FACT}, got {tuple(factors)}")
    if path in (None, "", "init") or not Path(path).exists():
        if path not in (None, "", "init"):
            print(f"learn.load: {path} does not exist, fresh init", flush=True)
        m = Model(**cfg)
        ag = Agent(m, Policy(m.d, m.k, goal=m.d - m.v), n, device, plan=plan)
        ag.train_device = train_device
        return ag
    st = torch.load(path, map_location="cpu", weights_only=False)
    m, p = Model(**st["cfg"]), Policy(**st["pcfg"])
    m.load_state_dict(st["model"])
    p.load_state_dict(st["policy"])
    ag = Agent(m, p, n, device, st, plan)
    ag.train_device = train_device
    return ag
