import copy

import torch
import torch.nn.functional as F


def logp(stick, btn, act):
    s = F.log_softmax(stick.float(), -1).gather(-1, act[..., :1]).squeeze(-1)
    b = act[..., 1:].float()
    return s + (b * F.logsigmoid(btn.float()) + (1 - b) * F.logsigmoid(-btn.float())).sum(-1)


def kl(stick, btn, s0, b0):
    ks = (F.softmax(stick.float(), -1) * (F.log_softmax(stick.float(), -1) - F.log_softmax(s0.float(), -1))).sum(-1)
    p, q = torch.sigmoid(btn.float()), torch.sigmoid(b0.float())
    kb = (p * (torch.log(p + 1e-6) - torch.log(q + 1e-6)) + (1 - p) * (torch.log(1 - p + 1e-6) - torch.log(1 - q + 1e-6))).sum(-1)
    return ks + kb


def entropy(stick, btn):
    p = torch.sigmoid(btn.float())
    return -(F.softmax(stick.float(), -1) * F.log_softmax(stick.float(), -1)).sum(-1) - (p * torch.log(p + 1e-6) + (1 - p) * torch.log(1 - p + 1e-6)).sum(-1)


def unroll(net, tok, prev, h, first, goal=None, gmap=None):
    out = []
    for t in range(len(tok)):
        h = h * (1 - first[t].float())[None, :, None]
        s, b, v, h = net(tok[t:t + 1], prev[t:t + 1], None if goal is None else goal[t:t + 1], h, None if gmap is None else gmap[t:t + 1])
        out.append((s[0], b[0], v[0]))
    return [torch.stack(x) for x in zip(*out)]


class PPO:
    def __init__(self, net, T=128, lr=1e-4, gamma=0.995, lam=0.95, clip=0.2, epochs=3, ent=0.003, beta_on=0.02, beta_off=1.0, warm=3, bc=1.0):
        for m in net.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
        self.net, self.prior = net, copy.deepcopy(net).eval()
        for p in self.prior.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(net.parameters(), lr=lr)
        self.T, self.gamma, self.lam, self.clip, self.epochs, self.ent, self.beta_on, self.beta_off, self.warm = T, gamma, lam, clip, epochs, ent, beta_on, beta_off, warm
        self.buf, self.updates, self.demos, self.bc, self.per = [], 0, [], bc, 4

    def add_demo(self, tok, prev, act, h0):
        self.demos = (self.demos + [(tok.detach(), prev.detach(), act.detach(), h0.detach().clone())])[-128:]

    def imitate(self):
        if not self.demos:
            return {}
        idx = torch.randperm(len(self.demos))[: self.per]
        loss = 0.0
        for k in idx.tolist():
            tok, prev, act, h0 = self.demos[k]
            s, b, _ = unroll(self.net, tok, prev, h0, torch.zeros(len(tok), tok.shape[1], dtype=torch.bool, device=tok.device))
            loss = loss - logp(s, b, act).mean() / len(idx)
        self.opt.zero_grad()
        (self.bc * loss).backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.opt.step()
        return {"bc": float(loss), "demos": len(self.demos)}

    def start(self, h, hp):
        self.h0, self.hp0, self.buf = h.detach().clone(), hp.detach().clone(), []

    def add(self, tok, prev, act, lp, v, r, done, first, on, goal=None, gmap=None):
        n, dev = tok.shape[0], tok.device
        goal = torch.zeros(n, self.net.cfg["goal"], device=dev) if goal is None else torch.as_tensor(goal, device=dev, dtype=torch.float32)
        gmap = torch.zeros(n, 0, device=dev) if gmap is None else torch.as_tensor(gmap, device=dev, dtype=torch.float16).flatten(1)
        self.buf.append((tok.half(), prev, act, lp, v, torch.as_tensor(r, device=dev, dtype=torch.float32), torch.as_tensor(done, device=dev), torch.as_tensor(first, device=dev), torch.as_tensor(on, device=dev, dtype=torch.bool), goal, gmap))
        return len(self.buf) >= self.T

    def update(self, v_last):
        tok, prev, act, lp, v, r, done, first, on, goal, gmap = [torch.stack(x) for x in zip(*self.buf)]
        gmap = gmap if gmap.shape[-1] else None
        adv, g = torch.zeros_like(r), torch.zeros_like(r[0])
        nv = v_last
        for t in reversed(range(len(r))):
            nd = 1 - done[t].float()
            delta = r[t] + self.gamma * nv * nd - v[t]
            g = delta + self.gamma * self.lam * nd * g
            adv[t], nv = g, v[t]
        ret, m = adv + v, on.float()
        n = m.sum().clamp(min=1)
        if m.sum() > 1:
            mu = (adv * m).sum() / n
            sd = (((adv - mu) ** 2 * m).sum() / n).sqrt()
            adv = (adv - mu) / (sd + 1e-6)
        with torch.no_grad():
            s0, b0, _ = unroll(self.prior, tok, prev, self.hp0, first, goal, gmap)
        stats = {}
        self.net.train()
        for _ in range(self.epochs):
            s, b, val = unroll(self.net, tok, prev, self.h0, first, goal, gmap)
            ratio = (logp(s, b, act) - lp).exp()
            pg = -torch.min(ratio * adv, ratio.clamp(1 - self.clip, 1 + self.clip) * adv)
            vl = (val - ret) ** 2
            k = kl(s, b, s0, b0)
            beta = torch.where(on, self.beta_on, self.beta_off)
            policy = 0.0 if self.updates < self.warm else ((pg - self.ent * entropy(s, b)) * m).sum() / n
            loss = policy + 0.5 * (vl * m).sum() / n + (beta * k).mean()
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
            stats = {"loss": float(loss), "pg": float((pg * m).sum() / n), "v": float((vl * m).sum() / n), "kl_on": float((k * m).sum() / n), "kl_off": float((k * (1 - m)).sum() / (1 - m).sum().clamp(min=1)), "on": int(m.sum()), "ret": float((r * m).sum())}
        stats |= self.imitate()
        self.net.eval()
        self.updates += 1
        return stats
