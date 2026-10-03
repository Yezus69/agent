import torch
import torch.nn as nn
import torch.nn.functional as F

COUNTERS = ("coins", "stars", "lives", "health")


def floor(k):
    return 0.01 if k > 2 else 0.004


class Policy(nn.Module):
    def __init__(self, factors, grid=(15, 20), d=768, proj=64, emb=256, hid=512):
        super().__init__()
        self.factors, self.grid, self.d = list(factors), tuple(grid), d
        self.cfg = {"factors": self.factors, "grid": list(grid), "d": d, "proj": proj, "emb": emb, "hid": hid}
        self.eye = nn.Sequential(nn.Conv2d(d, proj, 1), nn.GELU(), nn.Conv2d(proj, 64, 3, 1, 1), nn.GELU(), nn.Conv2d(64, 128, 3, 2, 1), nn.GELU(),
                                 nn.Conv2d(128, 128, 3, 2, 1), nn.GELU(), nn.AdaptiveAvgPool2d((4, 5)), nn.Flatten(), nn.Linear(2560, emb), nn.GELU())
        self.pad_in, self.count_in = nn.Linear(sum(factors), 128), nn.Linear(2 * len(COUNTERS), 32)
        self.gru = nn.GRU(emb + 160, hid)
        self.logits, self.hold, self.value, self.ahead = nn.Linear(hid, sum(factors)), nn.Linear(hid, len(factors)), nn.Linear(hid, 1), nn.Linear(hid, 3 * d)
        with torch.no_grad():
            for m in (self.logits, self.hold, self.value):
                m.weight.zero_()
                m.bias.zero_()
            ends = torch.tensor(self.factors).cumsum(0)
            self.logits.bias[ends[torch.tensor(self.factors) == 2] - 1] = -3.5
            self.hold.bias.fill_(2.2)

    def features(self, tok, prev, counts, h=None, first=None):
        T, B = tok.shape[:2]
        x = self.eye(tok.reshape(T * B, *self.grid, self.d).permute(0, 3, 1, 2).float()).view(T, B, -1)
        p = torch.cat([F.one_hot(prev[..., j].long(), k) for j, k in enumerate(self.factors)], -1).float()
        x = torch.cat([x, F.gelu(self.pad_in(p)), F.gelu(self.count_in(counts.float()))], -1)
        h = x.new_zeros(1, B, self.cfg["hid"]) if h is None else h
        if first is None:
            return self.gru(x, h)
        cuts = sorted({0, *first.any(-1).nonzero().flatten().tolist()}) + [T]
        out = []
        for t, end in zip(cuts, cuts[1:]):
            h = h * (~first[t])[None, :, None]
            y, h = self.gru(x[t:end], h)
            out.append(y)
        return torch.cat(out), h

    def heads(self, y):
        return self.logits(y), self.hold(y), self.value(y)[..., 0]

    @torch.no_grad()
    def step(self, tok, prev, counts, h=None):
        y, h = self.features(tok[None], prev[None], counts[None], h)
        lg, hd, v = self.heads(y[0])
        return lg, hd, v, h

    def dist(self, logits, hold):
        qs = [(1 - floor(k)) * F.softmax(x.float(), -1) + floor(k) / k for k, x in zip(self.factors, logits.split(self.factors, -1))]
        return qs, 0.02 + 0.96 * torch.sigmoid(hold.float())

    def logp(self, logits, hold, act, prev):
        qs, keep = self.dist(logits, hold)
        out = 0.0
        for j, q in enumerate(qs):
            same = (act[..., j] == prev[..., j]).float()
            out = out + torch.log(keep[..., j] * same + (1 - keep[..., j]) * q.gather(-1, act[..., j:j + 1].long()).squeeze(-1))
        return out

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

    def save(self, path):
        torch.save({"cfg": self.cfg, "net": self.state_dict()}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        c = torch.load(path, map_location="cpu", weights_only=False)
        net = cls(**c["cfg"])
        net.load_state_dict(c["net"])
        return net.to(device).eval()


def counters(values):
    v = torch.as_tensor(values, dtype=torch.float32)
    return torch.cat([torch.log1p(v.clamp(min=0)) / 5, (v >= 0).float()], -1)
