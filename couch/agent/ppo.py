import torch
import torch.nn.functional as F

HORIZONS = (15, 50, 150)


def gae(r, v, v_next, cut, gamma, lam):
    adv, g = torch.zeros_like(r), torch.zeros_like(r[0])
    for t in reversed(range(len(r))):
        keep = 1.0 - cut[t].float()
        nv = v_next if t == len(r) - 1 else v[t + 1]
        g = r[t] + gamma * nv * keep - v[t] + gamma * lam * keep * g
        adv[t] = g
    return adv


def future(cls, first, horizons=HORIZONS):
    T = len(cls)
    seg = first.long().cumsum(0)
    target, mask = torch.zeros(T, *cls.shape[1:-1], len(horizons), cls.shape[-1], device=cls.device), torch.zeros(T, *cls.shape[1:-1], len(horizons), dtype=torch.bool, device=cls.device)
    for j, k in enumerate(horizons):
        if k < T:
            target[:-k, ..., j, :] = cls[k:].float()
            mask[:-k, ..., j] = seg[k:] == seg[:-k]
    return target, mask


class PPO:
    def __init__(self, net, T=160, lr=2.5e-4, gamma=0.999, lam=0.95, clip=0.2, epochs=3, groups=4, ent=0.003, vf=0.5, aux=0.1):
        self.net, self.T, self.gamma, self.lam, self.clip, self.epochs, self.groups, self.ent, self.vf, self.aux = net, T, gamma, lam, clip, epochs, groups, ent, vf, aux
        self.opt = torch.optim.Adam(net.parameters(), lr=lr)
        self.rows, self.h0, self.updates = [], None, 0

    def add(self, h, tok, cls, prev, act, lp, v, counts, first, r, cut):
        if not self.rows:
            self.h0 = h.detach().clone()
        self.rows.append((tok.half(), cls.half(), prev.long(), act.long(), lp.float(), v.float(), counts.float(), torch.as_tensor(first, device=tok.device), torch.as_tensor(r, device=tok.device, dtype=torch.float32), torch.as_tensor(cut, device=tok.device)))
        return len(self.rows) >= self.T

    def update(self, v_next):
        tok, cls, prev, act, lp, v, counts, first, r, cut = [torch.stack(x) for x in zip(*self.rows)]
        h0, self.rows = self.h0, []
        adv = gae(r, v, v_next.float(), cut, self.gamma, self.lam)
        ret = adv + v
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        target, mask = future(cls, first)
        n, stats = tok.shape[1], {}
        self.net.train()
        for _ in range(self.epochs):
            for g in torch.randperm(n, device=tok.device).chunk(self.groups):
                y, _ = self.net.features(tok[:, g], prev[:, g], counts[:, g], h0[:, g], first[:, g])
                lg, hd, val = self.net.heads(y)
                ratio = (self.net.logp(lg, hd, act[:, g], prev[:, g]) - lp[:, g]).exp()
                pg = -torch.min(ratio * adv[:, g], ratio.clamp(1 - self.clip, 1 + self.clip) * adv[:, g]).mean()
                vl = F.smooth_l1_loss(val, ret[:, g])
                ent = self.net.entropy(lg, hd).mean()
                m = mask[:, g]
                pred = self.net.ahead(y).view(*y.shape[:2], len(HORIZONS), -1)
                aux = ((1 - F.cosine_similarity(pred, target[:, g], dim=-1)) * m).sum() / m.sum().clamp(min=1)
                loss = pg + self.vf * vl - self.ent * ent + self.aux * aux
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.opt.step()
                stats = {k: float(x.detach()) for k, x in (("pg", pg), ("v", vl), ("ent", ent), ("aux", aux), ("kl", (ratio - 1 - ratio.log()).mean()))}
        self.net.eval()
        self.updates += 1
        return stats | {"update": self.updates, "ret": float(r.sum()), "v_mean": float(v.mean())}
