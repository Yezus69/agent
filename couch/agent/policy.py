import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.replay import Tokens, store

COUNTERS = ("coins", "stars", "lives", "health")


def floor(k):
    return 0.01 if k > 2 else 0.004


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


def start_pad(factors):
    return [factors[0] // 2] + [0] * (len(factors) - 1)


def mlp(i, w, o):
    return nn.Sequential(nn.Linear(i, w), nn.LayerNorm(w), nn.GELU(), nn.Linear(w, w), nn.LayerNorm(w), nn.GELU(), nn.Linear(w, o))


class Policy(nn.Module):
    temp = 1.0

    def __init__(self, factors, grid=(15, 20), d=768, k=64, ch=128, emb=512, hid=512, z=64, width=512, bins=255, text=256):
        super().__init__()
        self.factors, self.grid, self.d, self.z, self.text = list(factors), tuple(grid), d, z, text
        self.cfg = {"factors": self.factors, "grid": list(grid), "d": d, "k": k, "ch": ch, "emb": emb, "hid": hid, "z": z, "width": width, "bins": bins, "text": text}
        A, c = sum(factors), z + 3 + text
        self.tokens = Tokens(d, k, grid)
        self.eye = nn.Sequential(nn.Conv2d(k, ch // 2, 3, 1, 1), nn.GELU(), nn.Conv2d(ch // 2, ch, 3, 2, 1), nn.GELU(), nn.Conv2d(ch, ch, 3, 2, 1), nn.GELU(),
                                 nn.AdaptiveAvgPool2d((4, 5)), nn.Flatten(), nn.Linear(20 * ch, emb), nn.LayerNorm(emb))
        self.pad_in, self.count_in = nn.Linear(A, 128), nn.Linear(2 * len(COUNTERS), 32)
        self.gru = nn.GRU(emb + 160, hid)
        self.actor = mlp(hid + c, width, A + len(factors))
        self.critics = nn.ModuleList(mlp(hid + A + c, width, 4 * bins) for _ in range(2))
        self.wm_in, self.wm, self.wm_out = nn.Linear(A, 128), nn.GRU(128, hid), nn.Linear(hid, d)
        self.advice = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, factors[0] + len(factors) - 1))
        self.register_buffer("sigma", torch.ones(4))
        self.register_buffer("pay", torch.zeros(4))
        self.register_buffer("bins", symexp(torch.linspace(-9, 9, bins)), persistent=False)
        self.register_buffer("W", torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.3, 1.0]]), persistent=False)
        with torch.no_grad():
            for m in (self.actor[-1], *(q[-1] for q in self.critics)):
                m.weight.zero_()
                m.bias.zero_()
            ends = torch.tensor(self.factors).cumsum(0)
            self.actor[-1].bias[ends[torch.tensor(self.factors) == 2] - 1] = -3.5
            self.actor[-1].bias[A:] = 2.2
        self.register_buffer("prior", self.actor[-1].bias.detach().clone(), persistent=False)

    def onehot(self, a):
        return torch.cat([F.one_hot(a[..., j].long(), k) for j, k in enumerate(self.factors)], -1).float()

    def features(self, tok, prev, counts, h=None, first=None, cuts=()):
        T, B = tok.shape[:2]
        x = self.eye(tok.flatten(0, 1).permute(0, 3, 1, 2)).view(T, B, -1)
        x = torch.cat([x, F.gelu(self.pad_in(self.onehot(prev))), F.gelu(self.count_in(counts.float()))], -1)
        h = x.new_zeros(1, B, self.cfg["hid"]) if h is None else h
        if first is None:
            return self.gru(x, h)
        cuts = sorted({0, *cuts}) + [T]
        out = []
        for t, end in zip(cuts, cuts[1:]):
            h = h * (~first[t])[None, :, None]
            y, h = self.gru(x[t:end], h)
            out.append(y)
        return torch.cat(out), h

    @torch.no_grad()
    def step(self, tok, prev, counts, h=None):
        return self.features(tok[None], prev[None], counts[None], h)[1]

    def ctx(self, g, mode, text=None):
        text = g.new_zeros(*g.shape[:-1], self.text) if text is None else text
        return torch.cat([g.float(), F.one_hot(mode.long(), 3).float(), text.float()], -1)

    def policy(self, h, c):
        out = self.actor(torch.cat([h, c.expand(*h.shape[:-1], -1)], -1))
        return out[..., :-len(self.factors)], out[..., -len(self.factors):]

    def q(self, h, a, c, critics=None):
        x = torch.cat([h.expand(*a.shape[:-1], -1), self.onehot(a), c.expand(*a.shape[:-1], -1)], -1)
        return torch.stack([m(x).unflatten(-1, (4, -1)) for m in critics or self.critics], -3)

    def value(self, logits):
        x, m = F.softmax(logits.float(), -1) * self.bins, len(self.bins) // 2
        return (x[..., :m].flip(-1) + x[..., -m:]).sum(-1)

    def advantage(self, h, cand, c):
        v = self.value(self.q(h, cand, c)).amin(-2)
        return v - v.mean(0)

    def combine(self, adv, mode):
        return (adv / self.sigma.clamp(min=1e-3) * self.W[mode.long()] * (self.pay >= 1e-7)).sum(-1)

    def candidates(self, lg, hd, prev, k, gen=None, fresh=False):
        E = lambda x, m: x.expand(m, *prev.shape[:-1], x.shape[-1])
        F_ = len(self.factors)
        hold = E(self.prior[-F_:], k // 2) - 1e9 * fresh
        return torch.cat([self.sample(E(lg, k - k // 2), E(hd, k - k // 2), E(prev, k - k // 2), gen), self.sample(E(self.prior[:-F_], k // 2), hold, E(prev, k // 2), gen)])

    @torch.no_grad()
    def act(self, h, c, mode, prev, gen=None, pick=0):
        lg, hd = self.policy(h, c)
        if not pick:
            return self.sample(lg, hd, prev, gen)
        cand = self.candidates(lg, hd, prev, pick, gen, fresh=True)
        k = self.combine(self.advantage(h, cand, c), mode).argmax(0)
        return cand[k, torch.arange(len(k), device=k.device)]

    def dist(self, logits, hold):
        qs = [(1 - floor(k)) * F.softmax(x.float() / (self.temp if k > 2 else 1.0), -1) + floor(k) / k for k, x in zip(self.factors, logits.split(self.factors, -1))]
        return qs, 0.02 + 0.96 * torch.sigmoid(hold.float())

    def logps(self, logits, hold, act, prev):
        qs, keep = self.dist(logits, hold)
        return torch.stack([torch.log(keep[..., j] * (act[..., j] == prev[..., j]).float() + (1 - keep[..., j]) * q.gather(-1, act[..., j:j + 1].long()).squeeze(-1)) for j, q in enumerate(qs)], -1)

    def logp(self, logits, hold, act, prev):
        return self.logps(logits, hold, act, prev).sum(-1)

    def soft(self, out):
        p = torch.sigmoid(out[..., self.factors[0]:].float())
        return [F.softmax(out[..., :self.factors[0]].float(), -1), *torch.stack([1 - p, p], -1).unbind(-2)]

    def mimic(self, logits, hold, prev, soft):
        qs, keep = self.dist(logits, hold)
        return sum(-(t * torch.log(keep[..., j, None] * F.one_hot(prev[..., j].long(), k) + (1 - keep[..., j, None]) * q)).sum(-1) for j, (k, t, q) in enumerate(zip(self.factors, soft, qs)))

    def entropy(self, logits, hold):
        qs, _ = self.dist(logits, hold)
        return sum(-(q * q.log()).sum(-1) for k, q in zip(self.factors, qs) if k > 2)

    def sample(self, logits, hold, prev, gen=None):
        qs, keep = self.dist(logits, hold)
        cols = []
        for j, q in enumerate(qs):
            s = torch.multinomial(q.reshape(-1, q.shape[-1]), 1, generator=gen).view(q.shape[:-1])
            stay = torch.rand(s.shape, device=s.device, generator=gen) < keep[..., j]
            cols.append(torch.where(stay, prev[..., j].long(), s))
        return torch.stack(cols, -1)

    def save(self, path, **extra):
        store({"cfg": self.cfg, "net": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        c = torch.load(path, map_location="cpu", weights_only=False)
        net = cls(**c["cfg"])
        net.load_state_dict(grow(net.state_dict(), c["net"]))
        return net.to(device).eval()


def grow(new, old):
    out = {}
    for k, v in old.items():
        w = new[k]
        if w.shape != v.shape:
            w = torch.zeros_like(w)
            w[tuple(slice(0, s) for s in v.shape)] = v
            v = w
        out[k] = v
    return out


def counters(values):
    v = torch.as_tensor(values, dtype=torch.float32)
    return torch.cat([torch.log1p(v.clamp(min=0)) / 5, (v >= 0).float()], -1)
