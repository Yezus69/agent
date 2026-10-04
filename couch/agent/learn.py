import copy
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.policy import start_pad, symlog

GAMMA = (0.9997, 0.9995, 0.99, 0.99)


def nstep(r, stop, v, gamma, n):
    T = len(v)
    g, live = torch.zeros_like(v), torch.ones_like(v)
    for j in range(n):
        g = g + live * gamma ** j * r[j:j + T]
        live = live * ~stop[j:j + T]
    return g + live * gamma ** n * v


def credit(r, stop, v, gamma, tr, lam=0.95):
    d, A = r + gamma * ~stop * v[1:] - v[:-1], [torch.zeros_like(v[0])]
    for t in reversed(range(len(d))):
        A.append(d[t] + gamma * lam * ~stop[t] * A[-1])
    return torch.stack(A[:0:-1])[1:tr + 1]


def twohot(x, bins):
    x = symlog(x).clamp(bins[0], bins[-1])
    i = torch.searchsorted(bins, x.contiguous()).clamp(1, len(bins) - 1)
    w = ((x - bins[i - 1]) / (bins[i] - bins[i - 1]))[..., None]
    return F.one_hot(i - 1, len(bins)) * (1 - w) + F.one_hot(i, len(bins)) * w


def shaped(p, first, up, dead, kappa=1.0):
    d0, d1 = dead[:-1], dead[1:]
    return torch.where(d1 & ~d0 & ~first[1:], -p[1:], torch.where(first[1:] | up[1:] | d0 | d1, 0.0, kappa * p[1:] - p[:-1]))


def ranking(phi, x, y, ok):
    p, k = phi(x.float()).squeeze(-1), len(ok)
    pair = F.softplus(-10 * torch.sign(y[:k] - y[k:]) * (p[:k] - p[k:]))
    return F.mse_loss(p, y) + 0.1 * (pair * ok).sum() / ok.sum().clamp(min=1)


def reach(first, ok, t, k, j=slice(None)):
    seg = first.long().cumsum(0)
    return (seg[t + k, j] == seg[t, j]) & ok[t + k, j]


class Learner:
    def __init__(self, net, replay, act=None, device="cuda", B=32, burn=40, train=80, n=10, K=16, near=15, far=(50, 150), later=(10, 1200), commit=8, lr=1e-4,
                 warm=20000, ratio=64.0, sync=10.0, seed=0, review=None, kappa=1.0, snap=120.0, need=480):
        assert 1 <= commit <= n
        self.net, self.replay, self.act, self.dev, self.commit = net.train(), replay, act, torch.device(device), commit
        self.B, self.burn, self.train, self.n, self.K, self.near, self.far, self.later = B, burn, train, n, K, near, far, later
        self.L, self.ahead, self.warm, self.ratio, self.sync = burn + train + n, max(near, *far) - n, warm, ratio, sync
        self.target = copy.deepcopy(net.critics).requires_grad_(False)
        net.eye.to(memory_format=torch.channels_last)
        decay = [p for m in (net.eye, net.pad_in, net.count_in, net.gru, net.critics) for p in m.parameters() if p.ndim >= 2]
        rest = [p for p in net.parameters() if all(p is not q for q in decay)]
        self.opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": rest, "weight_decay": 0.0}], lr=lr, foreach=True)
        self.start = torch.tensor(start_pad(net.factors), device=self.dev)
        self.gamma = torch.tensor(GAMMA, device=self.dev)
        self.gen = torch.Generator(self.dev).manual_seed(seed)
        self.lock, self.bank, self.phi, self.stop, self.error, self.thread = threading.Lock(), None, (None, None), False, None, None
        self.updates, self.trained, self.var = 0, 0, torch.zeros(len(GAMMA), device=self.dev)
        self.sums, self.t0, self.u0 = {}, time.time(), 0
        self.review, self.kappa, self.snap, self.need, self.fixed, self.health = review, kappa, snap, need, None, {}
        self.paid, self.paid_at, self.paid_labels = copy.deepcopy(net.progress).requires_grad_(False).eval(), time.time(), 0

    def context(self, b):
        phi, protos, tau = self.bank
        if self.phi[0] is not phi:
            self.phi = (phi, copy.deepcopy(phi).to(self.dev))
        phi, B = self.phi[1], self.B
        u = torch.rand(B, device=self.dev, generator=self.gen)
        kind, gcls = torch.where(u >= 0.8, 2, ((u >= 0.6) & bool(len(protos))).long()), b["goal"].float()
        kind = torch.where((kind == 0) & ~b["hind"], 2, kind)
        if len(protos):
            gcls = torch.where((kind == 1)[:, None], protos[torch.randint(len(protos), (B,))].to(self.dev).float(), gcls)
        with torch.no_grad():
            g = F.normalize(phi(gcls), dim=-1) * (kind < 2)[:, None]
            z = F.normalize(phi(b["cls"][:self.L].float()), dim=-1)
        arrived = (1 - (z * g).sum(-1) <= tau) & (kind < 2)
        mode = torch.cat([torch.zeros_like(kind), torch.where(kind < 2, 1, 2)])
        return torch.cat([torch.zeros_like(g), g]), mode, torch.cat([torch.zeros_like(arrived), arrived], 1), kind

    def fetch(self):
        b = self.replay.sample(self.B, self.L, self.ahead, self.burn, self.later)
        return b if b is None or self.dev.type == "cpu" else {k: v.pin_memory() for k, v in b.items()}

    def update(self, b=None):
        b = self.fetch() if b is None else b
        if b is None:
            return None
        b = {k: v.to(self.dev, non_blocking=True) for k, v in b.items()}
        self.fixed = b if self.fixed is None else self.fixed
        if self.updates % 1000 == 0:
            self.health = self.diagnose(self.fixed)
        loss, stats = self.losses(b)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.net.critics.parameters()), 0.005)
        if self.review is not None and time.time() - self.paid_at >= self.snap:
            self.paid.load_state_dict(self.net.progress.state_dict())
            self.paid_at, self.paid_labels = time.time(), self.review.count()
        self.updates, self.trained = self.updates + 1, self.trained + self.B * self.train
        for k, x in stats.items():
            self.sums[k] = self.sums.get(k, 0.0) + x.detach().float()
        return stats

    def unroll(self, b):
        net, L, bu, tr = self.net, self.L, self.burn, self.train
        tok, first, pad = net.tokens.decode(b["tok"]), b["first"], b["pad"].long()
        prev = torch.where(first[:L, :, None], self.start, torch.cat([b["pad0"][None].long(), pad[:L - 1]]))
        cnt, h = b["counts"], b["h"][None].float()
        with torch.no_grad():
            _, h = net.features(tok[:bu], prev[:bu], cnt[:bu], h, first[:bu])
        y, h = net.features(tok[bu:bu + tr], prev[bu:bu + tr], cnt[bu:bu + tr], h, first[bu:bu + tr])
        return tok, first, pad, prev, cnt, y, h

    def bonus(self, b):
        bu, L = self.burn, self.L
        if self.review is None or self.paid_labels < self.need:
            return torch.zeros_like(b["r_task"][bu + 1:L]), None
        with torch.no_grad():
            p = self.paid(b["cls"][bu:L].float()).squeeze(-1)
        return shaped(p, b["first"][bu:L], b["up"][bu:L], b["dead"][bu:L], self.kappa), p

    def losses(self, b):
        net, B, L, bu, tr, n, K = self.net, self.B, self.L, self.burn, self.train, self.n, self.K
        tok, first, pad, prev, cnt, y, h = self.unroll(b)
        cls = b["cls"]
        with torch.no_grad():
            y2, _ = net.features(tok[bu + tr:], prev[bu + tr:], cnt[bu + tr:], h, first[bu + tr:L])
        g, mode, arrived, kind = self.context(b)
        c = net.ctx(g, mode)
        two = lambda x: torch.cat([x, x], 1)
        P = slice(bu + 1, L)
        f, p = self.bonus(b)
        r = two(torch.stack([b["r_task"][P], torch.where(first[P], -0.01 / (1 - GAMMA[1]), -0.01), b["r_nov"][P], f], -1))
        cut = two(b["cut"][P])
        stop = torch.stack([cut, two(first[P]) | arrived[P], two(first[P]), cut], -1)
        Y, at, pv = two(torch.cat([y, y2])), two(pad[bu:bu + tr]), two(prev[bu:L])
        with torch.no_grad():
            net.pay.lerp_(r.abs().mean((0, 1)), 0.01)
            lg, hd = net.policy(Y, c)
            a = net.sample(lg.expand(4, *lg.shape), hd.expand(4, *hd.shape), pv.expand(4, *pv.shape), self.gen)
            v = net.value(net.q(Y, a, c, self.target)).amin(-2).mean(0)
            G, A, C = nstep(r, stop, v[n:], self.gamma, n), credit(r, stop, v, self.gamma, tr), self.commit
            o = slice(0 if C > 1 else B, None)
            Yc, cc = Y[C:C + tr, o], c[o]
            lg, hd = net.policy(Yc, cc)
            qc = net.value(net.q(Yc, net.candidates(lg, hd, pv[C:C + tr, o], K, self.gen, fresh=True), cc, self.target)).amin(-2)
            if C > 1:
                G = nstep(r, stop, torch.take_along_dim(qc, net.combine(qc - qc.mean(0), mode).argmax(0)[None, ..., None], 0)[0], self.gamma, C)
            else:
                G[:, B:, 1] = nstep(r[:, B:, 1], stop[:, B:, 1], qc[..., 1].amax(0), GAMMA[1], C)
            held, live = torch.ones_like(stop[:tr]), torch.ones_like(stop[:tr])
            for j in range(C):
                held &= ~live | two((pad[bu + j:bu + j + tr] == pad[bu:bu + tr]).all(-1))[..., None]
                live &= ~stop[j:j + tr]
        mask = torch.ones(tr, 2 * B, len(GAMMA), device=self.dev)
        mask[..., 1] = mode == 1
        fit = mask * held
        logits = net.q(Y[:tr], at, c)
        ce = -(twohot(G, net.bins)[..., None, :, :] * F.log_softmax(logits.float(), -1)).sum(-1).mean(-2)
        per = (ce * fit).sum((0, 1)) / fit.sum((0, 1)).clamp(min=1)
        lg, hd = net.policy(Y[:tr].detach(), c)
        keep = two(~(first[bu + 1:bu + tr + 1] | first[bu + 2:bu + tr + 2])).float()
        with torch.no_grad():
            kept = mask * keep[..., None]
            k = kept.sum((0, 1))
            m1, m2 = (A * kept).sum((0, 1)) / k.clamp(min=1), (A ** 2 * kept).sum((0, 1)) / k.clamp(min=1)
            self.var = torch.where(k > 0, 0.99 * self.var + 0.01 * m2, self.var)
            net.sigma.copy_((self.var / (1 - 0.99 ** (self.updates + 1))).sqrt())
            adv = net.combine(A, mode)
            w = adv.exp().clamp(max=20) * keep
        lp, ks = net.logp(lg, hd, at, pv[:tr]), keep.sum().clamp(min=1)
        actor, ent = -(w * lp).sum() / ks, net.entropy(lg, hd).mean()
        centred = lambda x: ((x - (x * keep).sum() / ks) * keep).flatten()
        wm, cos = self.world(y, pad, cls, first, b["ok"])
        q = (net.value(logits.detach()).mean(-2) * mask).sum((0, 1)) / mask.sum((0, 1)).clamp(min=1)
        hind = (kind == 0).float()
        got = self.review.batch(128) if self.review is not None else None
        pl = ranking(net.progress, *(v.to(self.dev, non_blocking=True) for v in got)) if got is not None else torch.zeros((), device=self.dev)
        prog = {"prog_loss": pl, "prog_mean": p.mean(), "prog_share": f.abs().sum() / (f.abs().sum() + b["r_task"][P].abs().sum()).clamp(min=1e-9)} if p is not None else {"prog_loss": pl}
        sd = (m2 - m1 ** 2).clamp(min=0).sqrt()
        stats = {f"{k}_{s}": x[i] for k, x in (("loss", per), ("q", q), ("adv", sd)) for i, s in enumerate(("task", "goal", "explore", "prog"))}
        stats |= {"actor": actor, "ent": ent, "wm": wm, "w_mean": w.sum() / ks, "w_max": w.max(),
                 "logp_adv": F.cosine_similarity(centred(lp.detach()), centred(adv), 0),
                 "option_rows": fit.sum() / mask.sum().clamp(min=1),
                 "arrival": (arrived[bu + 1:, B:].any(0) * hind).sum() / hind.sum().clamp(min=1), "at_goal": (arrived[bu:bu + tr, B:].float().mean(0) * hind).sum() / hind.sum().clamp(min=1)} | cos | prog
        return per.sum() + actor + wm + pl, stats

    def world(self, y, pad, cls, first, ok):
        net, bu, tr, B = self.net, self.burn, self.train, self.B
        t = torch.arange(bu, bu + tr, device=self.dev)
        x = torch.stack([pad[t + k] for k in range(self.near)])
        out, _ = net.wm(F.gelu(net.wm_in(net.onehot(x.flatten(1, 2)))), y.reshape(1, tr * B, -1))
        hit = torch.stack([reach(first, ok, t, k) for k in range(1, self.near + 1)])
        cs = F.cosine_similarity(net.wm_out(out).view(self.near, tr, B, -1), torch.stack([cls[t + k] for k in range(1, self.near + 1)]).float(), dim=-1)
        loss = ((1 - cs) * hit).sum() / hit.sum().clamp(min=1)
        i, j = torch.randint(tr, (16,), device=self.dev, generator=self.gen), torch.randint(B, (16,), device=self.dev, generator=self.gen)
        u = bu + i + torch.arange(max(self.far), device=self.dev)[:, None]
        out, _ = net.wm(F.gelu(net.wm_in(net.onehot(pad[u, j]))), y[i, j][None])
        cos = {f"cos_{k}": (cs[k - 1] * hit[k - 1]).sum() / hit[k - 1].sum().clamp(min=1) for k in (1, self.near)}
        for k in self.far:
            m = reach(first, ok, bu + i, k, j)
            c = F.cosine_similarity(net.wm_out(out[k - 1]), cls[bu + i + k, j].float(), dim=-1)
            loss = loss + ((1 - c) * m).sum() / m.sum().clamp(min=1) / len(self.far)
            cos[f"cos_{k}"] = (c * m).sum() / m.sum().clamp(min=1)
        return loss, cos

    @torch.no_grad()
    def diagnose(self, b):
        net, tr = self.net, self.train
        y = self.unroll(b)[5].flatten(0, 1).float()
        c = net.ctx(y.new_zeros(len(y), net.z), torch.zeros(len(y), dtype=torch.long, device=y.device))
        a = net.onehot(b["pad"][self.burn:self.burn + tr].flatten(0, 1))
        hidden = lambda m, x: [x := layer(x) for layer in m[:-1]][2::3]
        dormant = lambda acts: float(torch.cat([(h.abs() < 0.01).all(0) for h in acts]).float().mean())
        s = torch.linalg.svdvals(y)
        gain = lambda ms: float(torch.cat([m.weight for m in ms if isinstance(m, nn.LayerNorm)]).mean())
        return {"dormant_actor": dormant(hidden(net.actor, torch.cat([y, c], -1))), "dormant_critic": dormant([h for q in net.critics for h in hidden(q, torch.cat([y, a, c], -1))]),
                "gru_saturated": float((y.abs() > 0.99).all(0).float().mean()), "belief_srank": int((s.cumsum(0) / s.sum() < 0.99).sum()) + 1,
                "ln_eye": gain(net.eye), "ln_critic": gain([m for q in net.critics for m in q])}

    def stats(self):
        now, u = time.time(), self.updates
        out = {k: round(float(v) / max(u - self.u0, 1), 4) for k, v in self.sums.items()}
        out |= {"updates": u, "ups": round((u - self.u0) / (now - self.t0), 2), "replayed_per_tick": round(self.trained / max(self.replay.added(), 1), 2),
                "sigma": [round(float(s), 4) for s in self.net.sigma], "pay": [float(f"{float(s):.2g}") for s in self.net.pay], "prog_paid_labels": self.paid_labels} | self.health
        self.sums, self.t0, self.u0 = {}, now, u
        if self.error is not None:
            raise self.error
        return out

    def run(self, until=None):
        if self.dev.type == "cuda":
            torch.cuda.set_device(self.dev)
        try:
            while not self.stop and until is None and self.replay.added() < self.warm:
                time.sleep(0.1)
            with ThreadPoolExecutor(1) as pool:
                last, nxt = time.time(), pool.submit(self.fetch)
                while not self.stop and (until is None or time.time() < until):
                    if until is None and self.trained > self.ratio * self.replay.added():
                        time.sleep(0.005)
                        continue
                    b, nxt = nxt.result(), pool.submit(self.fetch)
                    self.update(b)
                    if self.act is not None and time.time() - last >= self.sync:
                        last = time.time()
                        with self.lock:
                            self.act.load_state_dict(self.net.state_dict())
        except Exception as e:
            self.error = e
            raise

    def begin(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def close(self):
        self.stop = True
        if self.thread is not None:
            self.thread.join()

    def behind(self, need):
        return self.thread is not None and self.thread.is_alive() and self.updates > 0 and self.trained < need * self.replay.added()
