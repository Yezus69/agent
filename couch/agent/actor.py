import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.forward import DEPTH, NB, START, Forward, quiet

VERBS = ("go", "jump", "pound")
PLAN, LAST, TIE = 12, 30, 0.3
XY = torch.tensor([[(c % 5 - 2) / 2, (c // 5 - 2) / 2] for c in range(25)])
BTN = 3


def verb_of(chunk):
    a, z = chunk[:, :20, 2] > 0, chunk[:, :20, 4] > 0
    ea = a & ~torch.cat([torch.zeros_like(a[:, :1]), a[:, :-1]], 1)
    ez = z & ~torch.cat([torch.zeros_like(z[:, :1]), z[:, :-1]], 1)
    first = torch.where(ea.any(1), ea.float().argmax(1), torch.full_like(ea[:, 0], 99, dtype=torch.long))
    j = torch.arange(20, device=chunk.device)[None]
    zafter = (ez & (j >= first[:, None] + 2) & (j <= first[:, None] + 12)).any(1)
    out = torch.full_like(first, -1)
    out[~ea.any(1) & ~ez.any(1)] = 0
    out[(first <= 12) & ~ez.any(1)] = 1
    out[(first <= 12) & zafter] = 2
    return out


@torch.no_grad()
def score(models, C, Q, Q0, chunks, prev):
    b, r = C.shape[0], chunks.shape[0] // C.shape[0]
    d = None
    for m in models:
        tr = m(C, Q, chunks, Q0)
        dm = torch.hypot(tr[..., 0], DEPTH * tr[..., 1])
        d = dm if d is None else torch.maximum(d, dm)
    ok, _ = quiet(chunks, prev.repeat_interleave(r, 0))
    j = torch.arange(chunks.shape[1], device=C.device)
    cost = d + TIE * (j - START).clamp(min=0)
    cost = cost.masked_fill(~ok | (j < START) | (j >= LAST), float("inf")).min(1).values
    return torch.where(torch.isinf(cost), d[:, LAST - 1] + 20, cost).view(b, r)


class Actor(nn.Module):
    def __init__(self, h=512, hid=512, plan=PLAN, verbs=len(VERBS)):
        super().__init__()
        self.cfg = {"h": h, "hid": hid, "plan": plan, "verbs": verbs}
        self.net = nn.Sequential(nn.Linear(h + 2 + verbs, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU())
        self.stick, self.btn = nn.Linear(hid, plan * 25), nn.Linear(hid, plan * BTN)
        self.register_buffer("xy", XY.clone())

    def forward(self, hc, q0, verb):
        x = self.net(torch.cat([hc, q0 / 100, verb], -1))
        return self.stick(x).view(-1, self.cfg["plan"], 25), self.btn(x).view(-1, self.cfg["plan"], BTN)

    def plan(self, hc, q0, verb, sample=False, gen=None):
        ls, lb = self(hc, q0, verb)
        s, b = ls.argmax(-1), (lb > 0).long()
        if sample:
            s[:, 0] = torch.multinomial(F.softmax(ls[:, 0], -1), 1, generator=gen)[:, 0]
            b[:, 0] = (torch.rand(lb[:, 0].shape, device=lb.device, generator=gen) < torch.sigmoid(lb[:, 0])).long()
        return torch.cat([s[..., None], b], -1)

    def chunks(self, pad, k, nb=NB):
        p = torch.cat([self.xy[pad[..., 0]], pad[..., 1:].float(), torch.zeros(*pad.shape[:2], nb - BTN, device=pad.device)], -1)
        return torch.cat([p, p[:, -1:].expand(-1, k - p.shape[1], -1)], 1)

    def save(self, path, **extra):
        torch.save({"cfg": self.cfg, "net": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cuda"):
        c = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(**c["cfg"])
        m.load_state_dict(c["net"])
        return m.to(device).eval()


def cells(chunk):
    return ((chunk[..., 0] * 2 + 2).round() + 5 * (chunk[..., 1] * 2 + 2).round()).long()


def targets(models, D, pools, rows, k, chunks, bs=256, dev="cuda", gen=None, log=print):
    out = {"row": [], "verb": [], "pad": [], "cost": [], "best": []}
    for s in range(0, len(rows), bs):
        i = rows[s:s + bs]
        a = D["a"][i]
        C, Q, Q0 = D["ctx"][a].to(dev), D["q"][i].to(dev), D["q0"][i].to(dev)
        prev = C[:, -(2 + NB):]
        for v, (pool, n) in enumerate(pools):
            j = pool[torch.randint(len(pool), (len(i), n), generator=gen)]
            ch = chunks[j.flatten(), :k].to(dev)
            cost = score(models, C, Q, Q0, ch, prev).cpu()
            b = cost.argmin(1)
            best = j[torch.arange(len(i)), b]
            out["row"].append(i), out["verb"].append(torch.full_like(i, v)), out["best"].append(best), out["cost"].append(cost.gather(1, b[:, None])[:, 0])
            ch = chunks[best, :PLAN]
            out["pad"].append(torch.cat([cells(ch)[..., None], (ch[..., 2:2 + BTN] > 0).long()], -1))
        if s % (bs * 50) == 0:
            log({"targets": s, "of": len(rows)})
    return {k_: torch.cat(v) for k_, v in out.items()}


def fit(m, D, T, steps=4000, bs=1024, lr=3e-4, seed=0, dev="cuda", log=print, held=None, DH=None):
    torch.manual_seed(seed)
    actor = Actor(m.cfg["h"]).to(dev)
    opt = torch.optim.AdamW(actor.parameters(), lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    n = len(T["row"])
    for s in range(steps):
        i = torch.randint(n, (bs,))
        r = T["row"][i]
        with torch.no_grad():
            hc = m.encode(D["ctx"][D["a"][r]].to(dev), D["q"][r].to(dev))
        ls, lb = actor(hc, D["q0"][r].to(dev), F.one_hot(T["verb"][i], len(VERBS)).float().to(dev))
        pad = T["pad"][i].to(dev)
        loss = F.cross_entropy(ls.flatten(0, 1), pad[..., 0].flatten()) + F.binary_cross_entropy_with_logits(lb, pad[..., 1:].float())
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if s % 200 == 0 or s == steps - 1:
            row = {"step": s, "loss": round(float(loss), 4), "acc0": round(float((ls[:, 0].argmax(-1) == pad[:, 0, 0]).float().mean()), 3)}
            if held is not None:
                row |= {f"held_{k_}": v for k_, v in nll(m, actor, DH, held, dev).items()}
            log(row)
    return actor.eval()


@torch.no_grad()
def nll(m, actor, D, T, dev, n=4096, seed=1):
    g = torch.Generator().manual_seed(seed)
    i = torch.randperm(len(T["row"]), generator=g)[:n]
    r = T["row"][i]
    verb = F.one_hot(T["verb"][i], len(VERBS)).float().to(dev)
    pad = T["pad"][i].to(dev)
    out = {}
    for name, rq in (("real", r), ("decoy", r[torch.randperm(len(r), generator=g)])):
        ls, lb = actor(m.encode(D["ctx"][D["a"][r]].to(dev), D["q"][rq].to(dev)), D["q0"][rq].to(dev), verb)
        out[name] = round(float(F.cross_entropy(ls.flatten(0, 1), pad[..., 0].flatten()) + F.binary_cross_entropy_with_logits(lb, pad[..., 1:].float())), 4)
        out[f"{name}_acc0"] = round(float((ls[:, 0].argmax(-1) == pad[:, 0, 0]).float().mean()), 3)
    return out
