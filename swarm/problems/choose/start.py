"""Where everybody starts. Each way is rolled out by a rule of thumb; at every point of it the net looks at what lies there and at what its own earlier ways brought, foretells for each
stretch whether something is gained, hurts or kills, and says how much it likes the way against the others of the moment."""
import math
import time

import torch
import torch.nn.functional as F
from torch import nn

DEV, CAP = "cuda", 12.0


def swing(v, a):
    """Turn ground vectors (..., 2) by the angle a (...)."""
    c, s = a.cos()[..., None], a.sin()[..., None]
    return torch.cat([c * v[..., :1] + s * v[..., 1:], -s * v[..., :1] + c * v[..., 1:]], -1)


def thumb(trail, turn, pads, ok):
    """What a push of the stick brings and how the pace fades, from the last 30 beats -> foreseen places of the 16 ways (n, 16, 8, 2), the pace now (n, 2)"""
    tr, yaw, st = trail[:, -31:, :2].float(), turn[:, -31:].float(), pads[1].float() / 100
    d = tr[:, 1:] - tr[:, :-1]
    was = torch.cat([torch.zeros_like(d[:, :1]), d[:, :-1]], 1)
    push = swing(st[:, -31:-1, :2], -yaw[:, :-1])  # the stick was meant against the view of that time
    w = ok[:, -31:-1].float() * (d.norm(dim=-1) < 3) * torch.exp(-(29 - torch.arange(30, device=tr.device)) / 15.0)
    X = torch.stack([push, was], -1)
    A, b = torch.einsum("nt,ntci,ntcj->nij", w, X, X), torch.einsum("nt,ntci,ntc->ni", w, X, d)
    u, v, z, r, t = A[:, 0, 0] + 0.3, A[:, 0, 1], A[:, 1, 1] + 0.1, b[:, 0] + 0.036, b[:, 1] + 0.05
    q = torch.stack([z * r - v * t, u * t - v * r], -1) / (u * z - v.square()).clamp_min(0.03)[:, None]
    a, f, now = q[:, 0].clamp(0, 2)[:, None, None], q[:, 1].clamp(0, 0.97)[:, None, None], d[:, -1] * (d[:, -1].norm(dim=-1, keepdim=True) < 3)
    v, x, out, p = now[:, None].expand(-1, 16, -1), 0, [], pads[0][..., :2].float() / 100
    for j in range(24):
        v = a * p[:, :, j] + f * v
        x = x + v
        out.append(x)
    return torch.stack(out[2::3], 2), now


class Look(nn.Module):
    """Attention in which near things count more: each head has its own reach."""

    def __init__(s, d, h, reach=False):
        super().__init__()
        s.h, s.q, s.kv, s.o = h, nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        s.reach = nn.Parameter(torch.linspace(-5, 1, h)) if reach else None

    def forward(s, x, y, ok=None, far=None):
        cut = lambda t: t.unflatten(-1, (s.h, -1)).transpose(1, 2)
        k, v = s.kv(y).chunk(2, -1)
        m = None if ok is None else torch.zeros_like(ok, dtype=x.dtype).masked_fill(~ok, -1e4)[:, None, None]
        if far is not None:
            m = m - far[:, None].to(x.dtype) * s.reach.exp()[None, :, None, None].to(x.dtype)
        return s.o(F.scaled_dot_product_attention(cut(s.q(x)), cut(k), cut(v), attn_mask=m).transpose(1, 2).flatten(-2))


class Block(nn.Module):
    def __init__(s, d, h=8):
        super().__init__()
        s.n = nn.ModuleList([nn.LayerNorm(d) for _ in range(4)])
        s.along, s.around, s.others = Look(d, h), Look(d, h, True), Look(d, h)
        s.mix = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(3 * d, d))

    def forward(s, x, mem, ok, far, mine):
        n, K, T, d = x.shape
        y = s.n[0](x).flatten(0, 1)
        x = x + s.along(y, y).unflatten(0, (n, K))  # the stretches of one way
        x = x + s.around(s.n[1](x).flatten(1, 2), mem, ok, far).unflatten(1, (K, T))  # what lies where it leads
        y = s.n[2](x).transpose(1, 2).flatten(0, 1)
        x = x + s.others(y, y, mine[:, None].expand(-1, T, -1).flatten(0, 1)).unflatten(0, (n, T)).transpose(1, 2)  # the other ways of the moment
        return x + s.mix(s.n[3](x))


class Net(nn.Module):
    def __init__(s, d=256, deep=3):
        super().__init__()
        mlp = lambda i: nn.Sequential(nn.Linear(i, d), nn.GELU(), nn.Linear(d, d))
        s.eye, s.mind, s.at, s.now = nn.Linear(192, d), nn.Linear(192, d), mlp(7), nn.Parameter(torch.randn(2, d) * 0.02)
        s.word, s.press = nn.Sequential(nn.Linear(768, 64), nn.GELU(), nn.Linear(64, d)), nn.Linear(3 * d, d)
        s.old, s.way, s.step = mlp(12 + 2 + 3 + 3 + 1 + 6), mlp(12 + 6 + 2), nn.Parameter(torch.randn(8, d) * 0.02)
        s.blocks, s.out = nn.ModuleList([Block(d) for _ in range(deep)]), nn.LayerNorm(d)
        s.events, s.like, s.path = nn.Linear(d, 4), nn.Linear(d, 1), nn.Linear(d, 2)

    @staticmethod
    def where(p):
        far = p.norm(dim=-1, keepdim=True)
        return torch.cat([torch.asinh(p), p / far.clamp_min(0.3), torch.log1p(far)], -1)

    def buttons(s, pads, word):
        return s.press(torch.einsum("nktb,nbd->nktd", pads[..., 4:].float() / 100, word).unflatten(2, (8, 3)).flatten(-2))

    def forward(s, b):
        kin, pace = thumb(b["trail"], b["trail_turn"], (b["pads"], b["trail_pads"]), b["trail_ok"])
        word = s.word(b["says"].float()).sum(2) * b["used"].float()[..., None]
        at = b["look_at"].float().nan_to_num().clamp(-300, 300)
        see = s.eye(b["look"].float() / 40) + s.mind(b["read"].float() / 32) + s.at(s.where(at)) + s.now[b["now"].long()]
        # its own earlier ways: what was pressed, where that led, what came of it
        place, have = b["before_at"].float().nan_to_num().clamp(-300, 300), b["before_have"].float()[..., None]
        end = place[:, :, 1:]
        old = torch.cat([(b["before_pads"][..., :4].float() / 100).unflatten(2, (8, 3)).flatten(-2), end[..., :2] - place[:, :, :-1, :2], torch.asinh(end), b["before_felt"].float().nan_to_num(), torch.log1p(b["before_age"].float().clamp_min(0))[:, :, None, None].expand(-1, -1, 8, -1) / 5, s.where(end)[..., :6]], -1)
        old = (s.old(old * have) + s.step + s.buttons(b["before_pads"], word)).flatten(1, 2)
        mem, ok = torch.cat([see, old], 1), torch.cat([b["look_ok"].bool(), b["before_have"].bool().flatten(1)], 1)
        lies = torch.cat([at, end.flatten(1, 2)], 1)[..., :2]
        far = torch.cdist(kin.flatten(1, 2), lies).clamp_max(40)  # how far everything lies from every point of every way
        way = torch.cat([(b["pads"][..., :4].float() / 100).unflatten(2, (8, 3)).flatten(-2), torch.asinh(kin), kin.diff(dim=2, prepend=torch.zeros_like(kin[:, :, :1])), kin / 10, pace[:, None, None].expand(-1, 16, 8, -1)], -1)
        x = s.way(way) + s.step + s.buttons(b["pads"], word)
        for block in s.blocks:
            x = block(x, mem, ok, far, b["mine"].bool())
        x = s.out(x)
        return s.like(x.mean(2)).float()[..., 0], s.events(x).float(), kin + s.path(x).float()


USED = ("pads", "mine", "look", "read", "look_at", "look_ok", "now", "says", "used", "before_pads", "before_at", "before_felt", "before_have", "before_age", "trail", "trail_turn", "trail_pads", "trail_ok")


def train(lessons, seconds, seed):
    t0 = time.time()
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    few = lambda k, v: v[:, -61:] if k.startswith("trail") else v
    D = {k: few(k, lessons[k]).to(DEV) for k in USED + ("way", "worth", "events")}
    names = {g: i for i, g in enumerate(sorted(set(lessons["games"])))}
    game = torch.tensor([names[g] for g in lessons["games"]], device=DEV)
    w, m = D["worth"].clamp(-CAP, CAP), D["mine"].bool()
    best, blind = w.masked_fill(~m, -1e9).amax(1), (w * m).sum(1) / m.sum(1).clamp_min(1)
    good = torch.nonzero((m.sum(1) > 1) & (best - blind > 0.05))[:, 0]
    chance = (1.0 / torch.bincount(game[good], minlength=len(names)).float().clamp_min(60))[game[good]]  # every game about as often
    net = Net().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05, betas=(0.9, 0.98), fused=True)
    step, start = 0, time.time()
    while (gone := (time.time() - start) / (seconds - (start - t0) - 3)) < 1:
        for g in opt.param_groups:
            g["lr"] = 4e-4 * min(1, (step + 1) / 150) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * gone)))
        i = good[torch.multinomial(chance, 64, replacement=True)]
        b = {k: v[i] for k, v in D.items()}
        with torch.autocast("cuda", torch.bfloat16):
            like, happens, path = net(b)
        mine = b["mine"].bool()
        v, top, low = w[i], best[i][:, None], blind[i][:, None]
        lost = (like.masked_fill(~mine, -1e4).softmax(-1) * (top - v)).sum(1) / (top - low)[:, 0].mean()  # what is lost if it picks by chance, the more often the more it likes a way
        rank = -((v / 1.0).masked_fill(~mine, -1e4).softmax(-1) * like.masked_fill(~mine, -1e4).log_softmax(-1).clamp_min(-50)).sum(-1)
        what = F.binary_cross_entropy_with_logits(happens, b["events"].float().clamp(0, 1), reduction="none", pos_weight=torch.tensor([4.0, 4.0, 8.0, 4.0], device=DEV)).mean((-1, -2))
        miss = (path - b["way"][..., :2].float().clamp(-60, 60)).norm(dim=-1).clamp_max(10).mean(-1)
        loss = lost.mean() + 0.3 * rank.mean() + ((what + 0.05 * miss) * mine).sum(1).div(mine.sum(1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 200 == 0:
            print(step, f"{time.time() - t0:.0f} s  lost {lost.mean().item():.3f} rank {rank.mean().item():.3f} events {what.mean().item():.3f}", flush=True)
    net.eval()

    def predict(ask):
        b = {k: few(k, ask[k]).to(DEV) for k in USED}
        with torch.autocast("cuda", torch.bfloat16):
            like, _, _ = net(b)
        return dict(worth=like)

    return predict
