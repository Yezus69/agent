"""Learn which experiment helps choose among other actions on subsequent attempts."""

import torch
from torch import nn

from couch.adapter.base import CELLS, stick_dir


def distances(pads):
    n, k, t, _ = pads.shape
    stick = torch.tensor([stick_dir(i) for i in range(CELLS)], device=pads.device)
    x = stick[pads[..., 0].long()]
    a = torch.cat((x[..., :2] * x[..., 2:] / 2, pads[..., 1:].float()), -1)
    d = torch.cdist(a.reshape(n, k, -1), a.reshape(n, k, -1), compute_mode="donot_use_mm_for_euclid_dist")
    return d / t**0.5


def center(x):
    return x - x.mean(-1, keepdim=True)


def normalize(x):
    y = center(x)
    return y / y.square().mean(-1, keepdim=True).sqrt().clamp_min(torch.finfo(x.dtype).eps)


class Inquiry(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.affinity = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, 1))
        self.relation = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.gain = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def predict(self, distance, observed):
        weight = self.affinity(distance.unsqueeze(-1)).squeeze(-1).softmax(-1)
        return (weight * normalize(observed).unsqueeze(-2)).sum(-1)

    def probe(self, probe_known, final_known, probe_final, observed):
        pair = torch.broadcast_tensors(
            probe_known[:, :, None, :], final_known[:, None, :, :],
            probe_final[:, :, :, None], normalize(observed)[:, None, None, :],
        )
        x = self.relation(torch.stack(pair, -1)).mean(3)
        return self.gain(x).squeeze(-1).mean(-1)


def reveal(net, probe_known, final_known, probe_final, observed, outcomes):
    n, p, q = probe_final.shape
    known = final_known[:, None].expand(n, p, q, -1)
    observations = observed[:, None].expand(n, p, -1)
    return net.predict(
        torch.cat((known, probe_final.unsqueeze(-1)), -1),
        torch.cat((observations, outcomes.unsqueeze(-1)), -1),
    )


def sample(d, scores, generator, batch, seen, probes):
    n, size = scores.shape
    if seen < 2 or probes < 1 or seen + probes >= size:
        raise ValueError("need history, experiments and separate final attempts")
    rows = torch.randint(n, (batch, 1), generator=generator, device=d.device)
    order = torch.rand(batch, size, generator=generator, device=d.device).argsort(1)
    x = d[rows[:, :, None], order[:, :, None], order[:, None, :]]
    y = scores[rows, order]
    end = seen + probes
    return x[:, seen:end, :seen], x[:, end:, :seen], x[:, seen:end, end:], y[:, :seen], y[:, seen:end], y[:, end:]


def train(net, d, scores, generator, steps=1000, batch=128):
    opt = torch.optim.AdamW(net.parameters())
    for i in range(steps):
        a, b, c, h, p, q = sample(d, scores, generator, batch, 2 + i % 2, 6)
        prediction = net.predict(b, h)
        loss = (center(prediction) - normalize(q)).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    opt = torch.optim.AdamW([*net.relation.parameters(), *net.gain.parameters()])
    for _ in range(steps):
        a, b, c, h, p, q = sample(d, scores, generator, batch, 2, 6)
        with torch.no_grad():
            before = net.predict(b, h).argmax(-1, keepdim=True)
            after = reveal(net, a, b, c, h, p).argmax(-1)
            utility = normalize(q)
            benefit = utility.gather(1, after) - utility.gather(1, before)
        gain = net.probe(a, b, c, h)
        loss = (center(gain) - center(benefit)).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
