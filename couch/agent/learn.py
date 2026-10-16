import copy
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.policy import start_pad
from couch.agent.replay import move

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
    return torch.stack(A[:0:-1])[:tr]


def twohot(x, bins):
    x = x.clamp(bins[0], bins[-1])
    i = torch.searchsorted(bins, x.contiguous()).clamp(1, len(bins) - 1)
    w = ((x - bins[i - 1]) / (bins[i] - bins[i - 1]))[..., None]
    return F.one_hot(i - 1, len(bins)) * (1 - w) + F.one_hot(i, len(bins)) * w


def advising(head, x, pad, w):
    out, k, known = head(x.float()), pad.shape[1] - 1, pad[:, 0] >= 0
    ce = (F.cross_entropy(out[:, :-k], pad[:, 0].long().clamp(min=0), reduction="none") * known).sum() / known.sum().clamp(min=1)
    return ce + F.binary_cross_entropy_with_logits(out[:, -k:], pad[:, 1:].float(), torch.where(pad[:, 1:] > 0, w[0], w[1]))


def reach(first, ok, t, k, j=slice(None)):
    seg = first.long().cumsum(0)
    return (seg[t + k, j] == seg[t, j]) & ok[t + k, j]


def met(told, gcmd, c):
    j = torch.where(told == 0, torch.arange(len(told), device=told.device)[:, None], -1).cummax(0).values
    return (told == 1) & (torch.where(j >= 0, gcmd.gather(0, j.clamp(min=0)), -1) == c)


def part(cuts, a, z):
    return [t - a for t in cuts if a <= t < z]


class Learner:
    def __init__(self, net, replay, act=None, device="cuda", B=64, burn=40, train=80, n=10, K=16, near=15, far=(50, 150), later=(10, 1200), commit=8, lr=1e-4,
                 warm=20000, ratio=64.0, sync=10.0, seed=0, review=None, goals=False, snap=120.0, need=480, advice=1.0, unlike=3.0, words=None, imitate=1.0, drop=0.2, comply=1.0):
        assert 1 <= commit <= n
        self.net, self.replay, self.act, self.dev, self.commit = net.train(), replay, act, torch.device(device), commit
        self.B, self.burn, self.train, self.n, self.K, self.near, self.far, self.later = B, burn, train, n, K, near, far, later
        self.L, self.ahead, self.warm, self.ratio, self.sync = burn + train + n, max(near, *far) - n, warm, ratio, sync
        self.target = copy.deepcopy(net.critics).requires_grad_(False)
        net.eye.to(memory_format=torch.channels_last)
        decay, rest = [p for p in net.parameters() if p.ndim >= 2], [p for p in net.parameters() if p.ndim < 2]
        self.opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": rest, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.99), foreach=True)
        self.start = torch.tensor(start_pad(net.factors), device=self.dev)
        self.gamma = torch.tensor(GAMMA, device=self.dev)
        self.gen = torch.Generator(self.dev).manual_seed(seed)
        self.lock, self.busy, self.bank, self.phi, self.stop, self.error, self.thread = threading.Lock(), threading.Lock(), None, (None, None), False, None, None
        self.updates, self.trained, self.var = 0, 0, torch.zeros(len(GAMMA), device=self.dev)
        self.sums, self.t0, self.u0 = {}, time.time(), 0
        self.review, self.goals, self.snap, self.need, self.advice, self.unlike, self.health = review, goals, snap, need, advice, unlike, {}
        self.words, self.imitate, self.drop, self.comply, self.G = words, imitate, drop, comply, None
        self.told = copy.deepcopy(net.advice).requires_grad_(False).eval()
        self.told_at, self.told_labels = time.time(), review.count() if review is not None else 0

    def context(self, b):
        phi, protos, tau = self.bank
        if self.phi[0] is not phi:
            self.phi = (phi, copy.deepcopy(phi).to(self.dev))
        phi, B = self.phi[1], self.B
        u = torch.rand(B, device=self.dev, generator=self.gen)
        kind, gcls = torch.where((u >= 0.8) | (not self.goals), 2, ((u >= 0.6) & bool(len(protos))).long()), b["goal"].float()
        kind = torch.where((kind == 0) & ~b["hind"], 2, kind)
        if self.goals and len(protos):
            gcls = torch.where((kind == 1)[:, None], protos[torch.randint(len(protos), (B,), device=protos.device)].to(self.dev).float(), gcls)
        with torch.no_grad():
            g = F.normalize(phi(gcls), dim=-1) * (kind < 2)[:, None]
            z = F.normalize(phi(b["cls"][:self.L].float()), dim=-1)
        arrived = (1 - (z * g).sum(-1) <= tau) & (kind < 2)
        did, told, cmd = b["gdid"][self.burn], b["told"], b["gcmd"][self.burn]
        keep = torch.rand(B, device=self.dev, generator=self.gen) >= self.drop
        said, heard, coin = (did >= 0) & keep, (told[self.burn] == 0) & keep, torch.rand(B, device=self.dev, generator=self.gen) < 0.5
        said, heard = said & ~(heard & coin), heard & ~(said & ~coin)
        start = torch.zeros_like(arrived[:self.burn])
        gone = torch.cat([start, ((b["gdid"][self.burn:self.L] != did) & (b["gdid"][self.burn:self.L] >= 0)).int().cummax(0).values.bool()])
        hit = torch.cat([start, met(told, b["gcmd"], cmd)[self.burn:].int().cummax(0).values.bool()])
        arrived, g = torch.where(said, gone, torch.where(heard, hit, arrived)), g * ~(said | heard)[:, None]
        mode = torch.cat([torch.zeros_like(kind), torch.where((kind < 2) | said | heard, 1, 2)])
        shown = self.texts(b["gcmd"][self.burn + self.train // 2]) * (torch.rand(B, 1, device=self.dev, generator=self.gen) >= self.drop)
        text = torch.where(said[:, None], self.texts(did), torch.where(heard[:, None], self.texts(cmd), shown * (mode[B:] == 2)[:, None]))
        return torch.cat([torch.zeros_like(g), g]), mode, torch.cat([torch.zeros_like(arrived), arrived], 1), kind, torch.cat([torch.zeros_like(text), text]), said.long() + 2 * heard.long()

    def obey(self, b, Y, a, r, f, mode, text):
        net, bu, tr, B = self.net, self.burn, self.train, self.B
        told, gc, out = b["told"], b["gcmd"], torch.zeros(tr, 2 * B, device=self.dev)
        c = gc[bu + tr // 2]
        on = (told[bu:bu + tr] == 0) & (gc[bu:bu + tr] == c) & (mode[B:] == 2) & (text[B:].abs().sum(-1) > 0)
        o = on.any(0).nonzero().flatten()
        if not self.comply or not len(o) or float(self.var[1]) <= 0:
            return out, on
        j = B + o
        ctx = net.ctx(Y.new_zeros(len(o), net.z), torch.ones(len(o), dtype=torch.long, device=self.dev), self.texts(c[o]))
        v = net.value(net.q(Y[:, j], a[:, :, j], ctx, self.target)).amin(-2).mean(0)[..., 1]
        A = credit(r[:, j, 1], f[:, j] | met(told, gc, c)[bu + 1:, o], v, GAMMA[1], tr)
        out[:, j] = self.comply * A * on[:, o] / net.sigma[1].clamp(min=1e-3)
        return out, on

    def texts(self, ids):
        v = self.words.vectors if self.words is not None else ()
        if not len(v):
            return torch.zeros(*ids.shape, self.net.text, device=self.dev)
        if self.G is None or len(self.G) != len(v):
            self.G = v.to(self.dev, torch.float32)
        return torch.where((ids >= 0)[..., None], self.G[ids.long().clamp_min(0)], 0.0)

    def fetch(self):
        return self.replay.sample(self.B, self.L, self.ahead, self.burn, self.later)

    def update(self, b=None):
        b = self.fetch() if b is None else b
        if b is None:
            return None
        if self.updates % 1000 == 0:
            self.health = self.diagnose(b)
        loss, stats = self.losses(b)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.net.critics.parameters()), 0.005)
        if self.review is not None and time.time() - self.told_at >= self.snap:
            self.told.load_state_dict(self.net.advice.state_dict())
            self.told_at, self.told_labels = time.time(), self.review.count()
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
            _, h = net.features(tok[:bu], prev[:bu], cnt[:bu], h, first[:bu], part(b["cuts"], 0, bu))
        y, h = net.features(tok[bu:bu + tr], prev[bu:bu + tr], cnt[bu:bu + tr], h, first[bu:bu + tr], part(b["cuts"], bu, bu + tr))
        return tok, first, pad, prev, cnt, y, h

    def heed(self, cls, h, c, prev, on):
        if self.review is None or self.told_labels < self.need:
            return torch.zeros((), device=self.dev)
        with torch.no_grad():
            soft = self.net.soft(self.told(cls.float()))
        return (self.net.mimic(*self.net.policy(h, c), prev, soft) * on).sum() / (on.sum() * len(h)).clamp(min=1)

    def losses(self, b):
        net, B, L, bu, tr, n, K = self.net, self.B, self.L, self.burn, self.train, self.n, self.K
        tok, first, pad, prev, cnt, y, h = self.unroll(b)
        cls = b["cls"]
        with torch.no_grad():
            y2, _ = net.features(tok[bu + tr:], prev[bu + tr:], cnt[bu + tr:], h, first[bu + tr:L], part(b["cuts"], bu + tr, L))
        g, mode, arrived, kind, text, src = self.context(b)
        said, heard = src == 1, src == 2
        c = net.ctx(g, mode, text)
        two = lambda x: torch.cat([x, x], 1)
        P = slice(bu + 1, L)
        r, f = two(torch.stack([b["r_task"][P], torch.where(first[P], -0.01 / (1 - GAMMA[1]), -0.01), b["r_nov"][P], b["r_rev"][P]], -1)), two(first[P])
        stop = torch.stack([f, f | arrived[P], f, f], -1)
        Y, at, pv = two(torch.cat([y, y2])), two(pad[bu:bu + tr]), two(prev[bu:L])
        with torch.no_grad():
            net.pay.lerp_(r.abs().mean((0, 1)), 0.01)
            lg, hd = net.policy(Y, c)
            a = net.sample(lg.expand(4, *lg.shape), hd.expand(4, *hd.shape), pv.expand(4, *pv.shape), self.gen)
            v = net.value(net.q(Y, a, c, self.target)).amin(-2).mean(0)
            G, A, C = nstep(r, stop, v[n:], self.gamma, n), credit(r, stop, v, self.gamma, tr), self.commit
            if C > 1 or self.goals:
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
        told, gc = b["told"][bu:bu + tr], b["gcmd"][bu:bu + tr]
        mask[..., 1] = (mode == 1) & ~arrived[bu:bu + tr] & torch.cat([torch.ones_like(told, dtype=torch.bool), ~heard | ((told == 0) & (gc == gc[0]))], 1)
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
            ob, obeyed = self.obey(b, Y, a, r, f, mode, text)
            adv = net.combine(A, mode) + ob
            w = adv.exp().clamp(max=20) * keep * ~arrived[bu:bu + tr]
            lost = (-two(b["r_rev"][bu + 2:bu + 2 + tr]) / net.sigma[3].clamp(min=1e-3)).clamp(0, self.unlike) * keep * (mode != 1)
        lps, ks = net.logps(lg, hd, at, pv[:tr]), keep.sum().clamp(min=1)
        lp = lps.sum(-1)
        actor, ent = -(w * lp + lost * torch.log(-torch.expm1(lps)).sum(-1)).sum() / ks, net.entropy(lg, hd).mean()
        heed = self.heed(cls[bu:bu + tr], Y[:tr, B:].detach(), c[B:], pv[:tr, B:], ((mode[B:] == 2) & (text[B:].abs().sum(-1) == 0)).float())
        centred = lambda x: ((x - (x * keep).sum() / ks) * keep).flatten()
        wm, cos = self.world(y, pad, cls, first, b["ok"])
        did = b["gdid"][bu:bu + tr]
        on = ((did >= 0) & (keep[:, :B] > 0)).float()
        seen = ((kind == 0) & (src == 0)) & ~arrived[bu:bu + tr, B:] & (keep[:, B:] > 0)
        imit = torch.zeros((), device=self.dev)
        if self.imitate and on.any():
            cb = net.ctx(y.new_zeros(tr, B, net.z), torch.full((tr, B), 2, device=self.dev), self.texts(did))
            imit = -(net.logps(*net.policy(y.detach(), cb), pad[bu:bu + tr], prev[bu:bu + tr]).sum(-1) * on).sum() / on.sum()
        if self.imitate and seen.any():
            imit = imit - (net.logps(*net.policy(y.detach(), c[B:]), pad[bu:bu + tr], prev[bu:bu + tr]).sum(-1) * seen).sum() / seen.sum()
        q = (net.value(logits.detach()).mean(-2) * mask).sum((0, 1)) / mask.sum((0, 1)).clamp(min=1)
        hind = (kind == 0).float()
        ad = self.review.pads(256) if self.review is not None else None
        af = advising(net.advice, *(move(v, self.dev) for v in ad)) if ad is not None else torch.zeros((), device=self.dev)
        sd = (m2 - m1 ** 2).clamp(min=0).sqrt()
        stats = {f"{k}_{s}": x[i] for k, x in (("loss", per), ("q", q), ("adv", sd)) for i, s in enumerate(("task", "goal", "explore", "prog"))}
        stats |= {"actor": actor, "ent": ent, "wm": wm, "w_mean": w.sum() / ks, "w_max": w.max(), "lost": lost.sum() / ks,
                 "logp_adv": F.cosine_similarity(centred(lp.detach()), centred(adv), 0),
                 "option_rows": fit.sum() / mask.sum().clamp(min=1), "rev_share": b["r_rev"][P].abs().sum() / (b["r_rev"][P].abs().sum() + b["r_task"][P].abs().sum()).clamp(min=1e-9),
                 "advice": heed, "advice_fit": af, "imit": imit, "imit_on": on.mean(), "said": said.float().mean(), "said_done": (arrived[bu + 1:, B:].any(0) * said).sum() / said.sum().clamp(min=1),
                 "heard": heard.float().mean(), "heard_done": (arrived[bu + 1:, B:].any(0) * heard).sum() / heard.sum().clamp(min=1), "obey": obeyed.float().mean(),
                 "obey_adv": ob[:, B:].sum() / obeyed.sum().clamp(min=1),
                 "arrival": (arrived[bu + 1:, B:].any(0) * hind).sum() / hind.sum().clamp(min=1), "at_goal": (arrived[bu:bu + tr, B:].float().mean(0) * hind).sum() / hind.sum().clamp(min=1)} | cos
        return per.sum() + actor + wm + af + self.advice * heed + self.imitate * imit, stats

    def world(self, y, pad, cls, first, ok):
        net, bu, tr, B = self.net, self.burn, self.train, self.B
        t = torch.arange(bu, bu + tr, device=self.dev)
        x = torch.stack([pad[t + k] for k in range(self.near - 1)])
        out, _ = net.wm(F.gelu(net.wm_in(net.onehot(x.flatten(1, 2)))), y.reshape(1, tr * B, -1))
        out = torch.cat([y.reshape(1, tr * B, -1), out])
        hit = torch.stack([reach(first, ok, t, k) for k in range(1, self.near + 1)])
        cs = F.cosine_similarity(net.wm_out(out).view(self.near, tr, B, -1), torch.stack([cls[t + k] for k in range(1, self.near + 1)]).float(), dim=-1)
        loss = ((1 - cs) * hit).sum() / hit.sum().clamp(min=1)
        i, j = torch.randint(tr, (16,), device=self.dev, generator=self.gen), torch.randint(B, (16,), device=self.dev, generator=self.gen)
        u = bu + i + torch.arange(max(self.far) - 1, device=self.dev)[:, None]
        out, _ = net.wm(F.gelu(net.wm_in(net.onehot(pad[u, j]))), y[i, j][None])
        out = torch.cat([y[i, j][None], out])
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
        dormant = lambda acts: float(torch.cat([h.amax(0) < 0.01 for h in acts]).float().mean())
        s = torch.linalg.svdvals(y)
        gain = lambda ms: float(torch.cat([m.weight for m in ms if isinstance(m, nn.LayerNorm)]).mean())
        mag = lambda m: float(torch.cat([p.abs().flatten() for p in m.parameters() if p.ndim >= 2]).mean())
        return {"dormant_actor": dormant(hidden(net.actor, torch.cat([y, c], -1))), "dormant_critic": dormant([h for q in net.critics for h in hidden(q, torch.cat([y, a, c], -1))]),
                "gru_saturated": float((y.abs() > 0.99).all(0).float().mean()), "belief_srank": int((s.cumsum(0) / s.sum() < 0.99).sum()) + 1,
                "ln_eye": gain(net.eye), "ln_critic": gain([m for q in net.critics for m in q]), "w_actor": mag(net.actor), "w_critic": mag(net.critics), "w_gru": mag(net.gru)}

    def stats(self):
        if self.error is not None:
            raise self.error
        now, u = time.time(), self.updates
        out = {k: round(float(v) / max(u - self.u0, 1), 4) for k, v in self.sums.items()}
        out |= {"updates": u, "ups": round((u - self.u0) / (now - self.t0), 2), "replayed_per_tick": round(self.trained / max(self.replay.added(), 1), 2),
                "sigma": [round(float(s), 4) for s in self.net.sigma], "pay": [float(f"{float(s):.2g}") for s in self.net.pay], "told_labels": self.told_labels} | self.health
        self.sums, self.t0, self.u0 = {}, now, u
        return out

    def state(self):
        return copy.deepcopy({"opt": self.opt.state_dict(), "target": self.target.state_dict(), "updates": self.updates, "trained": self.trained, "var": self.var, "gen": self.gen.get_state()})

    def load(self, s):
        self.opt.load_state_dict(s["opt"])
        self.target.load_state_dict(s["target"])
        self.updates, self.trained, self.u0, self.var = s["updates"], s["trained"], s["updates"], s["var"].to(self.dev)
        self.gen.set_state(s["gen"])

    def run(self):
        try:
            if self.dev.type == "cuda":
                torch.cuda.set_device(self.dev)
            while not self.stop and self.replay.added() < self.warm:
                time.sleep(0.1)
            with ThreadPoolExecutor(1) as pool:
                last, nxt = time.time(), pool.submit(self.fetch)
                while not self.stop:
                    if self.trained > self.ratio * self.replay.added():
                        time.sleep(0.005)
                        continue
                    b, nxt = nxt.result(), pool.submit(self.fetch)
                    with self.busy:
                        self.update(b)
                    if self.act is not None and time.time() - last >= self.sync:
                        last, sd = time.time(), {k: v.to(next(self.act.parameters()).device, non_blocking=True) for k, v in self.net.state_dict().items()}
                        with self.lock:
                            self.act.load_state_dict(sd)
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
