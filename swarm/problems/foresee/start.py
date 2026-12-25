"""Where everybody starts. A rule of thumb reads off the last three seconds how fast and how slippery this body is and rolls it out beat by beat for each way; a small net
sees the way, the last seconds and minute, its own earlier ways, the buttons' meaning and the patches around, and sets for each stretch how the push, its direction, the slide and
the kept pace differ from the rule, plus a small free correction."""
import math
import time

import torch
import torch.nn.functional as F
from torch import nn

DEV = "cuda"


def swing(v, a):
    """Turn ground vectors (..., 2) by the angle a (...)."""
    c, s = a.cos()[..., None], a.sin()[..., None]
    return torch.cat([c * v[..., :1] + s * v[..., 1:], -s * v[..., :1] + c * v[..., 1:]], -1)


def thumb(trail, turn, pads, ok):
    """What a push of the stick brings and how the pace fades, from the last 30 beats -> foreseen places of the 16 ways (n, 16, 8, 2)"""
    tr, yaw, st = trail[:, -31:, :2].float(), turn[:, -31:].float(), pads[1].float() / 100
    d = tr[:, 1:] - tr[:, :-1]
    was = torch.cat([torch.zeros_like(d[:, :1]), d[:, :-1]], 1)
    push = swing(st[:, -31:-1, :2], -yaw[:, :-1])  # the stick was meant against the view of that time
    w = ok[:, -31:-1].float() * (d.norm(dim=-1) < 3) * torch.exp(-(29 - torch.arange(30, device=tr.device)) / 15.0)
    X = torch.stack([push, was], -1)
    A = torch.einsum("nt,ntci,ntcj->nij", w, X, X)
    b = torch.einsum("nt,ntci,ntc->ni", w, X, d)
    u, v, z = A[:, 0, 0]+0.3, A[:, 0, 1], A[:, 1, 1]+0.1
    r, t = b[:, 0]+0.036, b[:, 1]+0.05
    q = torch.stack([z*r-v*t, u*t-v*r], -1) / (u*z-v.square()).clamp_min(0.03)[:, None]
    a, f, v = q[:, 0].clamp(0, 2)[:, None, None], q[:, 1].clamp(0, 0.97)[:, None, None], (d[:, -1] * (d[:, -1].norm(dim=-1, keepdim=True) < 3))[:, None].expand(-1, 16, -1)
    x, out, p = torch.zeros_like(v), [], pads[0][..., :2].float() / 100
    for j in range(24):
        v = a * p[:, :, j] + f * v
        x = x + v
        out.append(x)
    return torch.stack(out[2::3], 2), a, f, d[:, -1] * (d[:, -1].norm(dim=-1, keepdim=True) < 3)


class Block(nn.Module):
    def __init__(s, d, h=6):
        super().__init__()
        s.h, s.n1, s.n2, s.n3 = h, nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        s.q, s.kv, s.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        s.q2, s.kv2, s.o2 = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def look(s, q, kv, x, y, mask=None):
        cut = lambda t: t.unflatten(-1, (s.h, -1)).transpose(1, 2)
        k, v = kv(y).chunk(2, -1)
        return F.scaled_dot_product_attention(cut(q(x)), cut(k), cut(v), attn_mask=mask).transpose(1, 2).flatten(-2)

    def forward(s, x, mem, seen, many):
        y = s.n1(x).unflatten(1, (many, 8)).flatten(0, 1)  # the eight stretches of one way see each other
        x = x + s.o(s.look(s.q, s.kv, y, y)).unflatten(0, (-1, many)).flatten(1, 2)
        x = x + s.o2(s.look(s.q2, s.kv2, s.n2(x), mem, seen))  # every way looks at the ground and at the last seconds
        return x + s.mlp(s.n3(x))


class Net(nn.Module):
    def __init__(s, d=384, deep=2):
        super().__init__()
        s.eye, s.at, s.past, s.when = nn.Linear(512, d), nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, d)), nn.Linear(3 * 8, d), nn.Parameter(torch.randn(20, d) * 0.02)
        s.ask, s.step = nn.Sequential(nn.Linear(3 * 4 + 6 + 30, d), nn.GELU(), nn.Linear(d, d)), nn.Parameter(torch.randn(8, d) * 0.02)
        s.blocks, s.norm, s.way, s.worth = nn.ModuleList([Block(d) for _ in range(deep)]), nn.LayerNorm(d), nn.Linear(d, 3), nn.Linear(d, 1)
        s.does = nn.Sequential(nn.Linear(512, 64), nn.GELU(), nn.Linear(64, d))
        s.press = nn.Linear(3 * d, d)
        s.old, s.oldstep = nn.Sequential(nn.Linear(3 * 4 + 14, d), nn.GELU(), nn.Linear(d, d)), nn.Parameter(torch.randn(8, d) * 0.02)
        s.long, s.lwhen = nn.Sequential(nn.Linear(5 * 4 + 5, d), nn.GELU(), nn.Linear(d, d)), nn.Parameter(torch.randn(60, d) * 0.02)
        s.body = nn.Linear(d, 7)
        nn.init.zeros_(s.body.weight), nn.init.zeros_(s.body.bias)
        nn.init.zeros_(s.way.weight), nn.init.zeros_(s.way.bias)

    def buttons(s, pads, does):
        """what is pressed, by what the booklet says it does -> (n, K, 8, d)"""
        e = torch.einsum("nktb,nbd->nktd", pads[..., 4:].float() / 100, does.float())
        return s.press(e.unflatten(2, (8, 3)).flatten(-2))

    def life(s, b, does):
        at = torch.nan_to_num(b["before_at"].float())
        have = b["before_have"].float()[..., None]
        go, come = at.diff(dim=2) * have, (at[:, :, 1:] - at[:, :, :1]) * have
        prev = torch.cat([torch.zeros_like(go[:, :, :1]), go[:, :, :-1]], 2)
        age = torch.log1p(b["before_age"].float().clamp_min(0))[:, :, None, None].expand(-1, -1, 8, -1) / 5
        old = torch.cat([(b["before_pads"][..., :4].float() / 100).unflatten(2, (8, 3)).flatten(-2), go, prev, torch.asinh(come), torch.nan_to_num(b["before_felt"].float()) * have, have, age], -1)
        old = (s.old(old) + s.oldstep + s.buttons(b["before_pads"], does)).flatten(1, 2)
        tr, yaw, st = b["trail"][:, -301:].float(), b["trail_turn"][:, -301:].float(), b["trail_pads"][:, -301:].float() / 100
        ok = b["trail_ok"][:, -301:-1].float()[..., None]
        d = tr.diff(dim=1).clamp(-3, 3) * ok
        push = swing(st[:, :-1, :2], -yaw[:, :-1]) * ok
        t = torch.cat([push.unflatten(1, (60, 5)).flatten(-2), d[..., :2].unflatten(1, (60, 5)).flatten(-2), d.unflatten(1, (60, 5)).sum(2), yaw[:, :-1].unflatten(1, (60, 5))[:, :, -1:].sin(), yaw[:, :-1].unflatten(1, (60, 5))[:, :, -1:].cos()], -1)
        return old, s.long(t) + s.lwhen, b["before_have"].bool().flatten(1), ok[..., 0].bool().unflatten(1, (60, 5)).any(-1)

    def forward(s, b):
        does = s.does(b["does"].float()) * b["used"].float()[..., None]
        kin, gain, fade, pace = thumb(b["trail"], b["trail_turn"], (b["pads"], b["trail_pads"]), b["trail_ok"])
        n, K = kin.shape[:2]
        size = kin[:, :, -1].norm(dim=-1).amax(1).clamp_min(0.5)[:, None, None, None]
        at = b["seen_at"].float()
        far = at.norm(dim=-1, keepdim=True)
        see = s.eye(b["seen"].float()) + s.at(torch.cat([torch.asinh(at), at / far.clamp_min(0.1)], -1))
        t = torch.cat([torch.asinh(b["trail"][:, -60:].float()), b["trail_turn"][:, -60:, None].float(), b["trail_pads"][:, -60:].float() / 100], -1)
        past = s.past(t.unflatten(1, (20, 3)).flatten(-2)) + s.when
        old, long, okold, oklong = s.life(b, does)
        mem = torch.cat([past, see, old, long], 1)
        seen = torch.cat([b["trail_ok"][:, -60::3] | True, b["seen_ok"].bool(), okold, oklong], 1)[:, None, None]
        tr = b["trail"][:, -61:].float()
        vel = tr.diff(dim=1)
        valid = b["trail_ok"][:, -61:-1,None].float() * (vel.norm(dim=-1,keepdim=True)<3)
        vel = vel * valid
        yaw = b["trail_turn"][:,-61:-1].float()
        press = b["trail_pads"][:,-61:-1].float()/100
        push = swing(press[...,:2],-yaw) * valid
        speed = vel[...,:2].norm(dim=-1,keepdim=True)
        along = (push*vel[...,:2]).sum(-1,keepdim=True)
        side = push[..., :1]*vel[..., 1:2] - push[..., 1:2]*vel[..., :1]
        omega = b["trail_turn"][:, -61:].float().diff(dim=1).sin()[..., None]*valid
        camera = press[..., 2:3]*valid
        stat = []
        for w in (3,15,60):
            def avg(x):
                return x[:,-w:].sum(1)/valid[:,-w:].sum(1).clamp_min(1)
            stat.extend([avg(side)*4, avg(omega)*4, avg(omega.abs())*4, avg(camera)])
            stat.extend([avg(speed)*4,avg(along)*4,avg(push.square().sum(-1,keepdim=True)),speed[:,-w:].amax(1)*3])
        body = torch.cat(stat+[vel[:,-1]*4,vel[:,-3:].mean(1)*4],-1)
        q = torch.cat([(b["pads"][..., :4].float() / 100).unflatten(2, (8, 3)).flatten(-2), torch.asinh(kin), kin.diff(dim=2, prepend=torch.zeros_like(kin[:, :, :1])), kin / size, body[:,None,None].expand(-1,K,8,-1)], -1)
        x = (s.ask(q) + s.step + s.buttons(b["pads"], does)).flatten(1, 2)
        for block in s.blocks:
            x = block(x, mem, seen, K)
        x = s.norm(x).unflatten(1, (K, 8))
        h = s.body(x).float()  # how this body answers in each stretch: push, slide, and how much of the pace it has is kept
        a = ((gain + 0.02) * torch.exp(h[..., 0].clamp(-4, 4))).repeat_interleave(3, 2)
        f = torch.sigmoid(torch.logit(fade.clamp(0.02, 0.97)) + h[..., 1]).repeat_interleave(3, 2)
        v, at, out, p = pace[:, None].expand(-1, K, -1) * torch.exp(h[:, :, :1, 2].clamp(-4, 2)), 0, [], b["pads"][..., :2].float() / 100
        p = swing(p, h[..., 6].repeat_interleave(3, 2))
        for j in range(24):
            v = a[:, :, j, None] * p[:, :, j] + f[:, :, j, None] * v
            at = at + v
            out.append(at)
        kin = torch.stack(out[2::3], 2)
        steer = p.unflatten(2, (8, 3)).mean(3)
        speed_scale = speed[:, -15:].mean(1)[:, None, None] * 3
        correction = steer * (h[..., 3:4] + h[..., 4:5] * speed_scale) + h[..., 5:6] * pace[:, None, None] * 3
        kin = kin + correction.cumsum(2)
        return torch.cat([kin, torch.zeros_like(kin[..., :1])], -1) + s.way(x).float() * size, s.worth(x.mean(2)).float()[..., 0]


USED = ("pads", "seen", "seen_at", "seen_ok", "trail", "trail_turn", "trail_pads", "trail_ok", "before_pads", "before_at", "before_felt", "before_have", "before_age", "does", "used")


def train(lessons, seconds, seed):
    t0 = time.time()
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    D = {k: (lessons[k][:, -301:] if k.startswith("trail") else lessons[k]).to(DEV) for k in USED + ("way", "worth", "mine")}
    n = len(D["way"])
    net = Net().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05, betas=(0.9, 0.98), fused=True)
    step, start = 0, time.time()
    while (gone := (time.time() - start) / (seconds - (start - t0) - 3)) < 1:
        for g in opt.param_groups:
            g["lr"] = 3e-4 * min(1, (step + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * gone)))
        i = torch.randint(n, (64,), device=DEV)
        b = {k: v[i] for k, v in D.items()}
        with torch.autocast("cuda", torch.bfloat16):
            way, worth = net(b)
        y, mine = b["way"], b["mine"].float()
        far = ((y[:, :, -1, :2].norm(dim=-1) * mine).sum(1) / mine.sum(1).clamp_min(1)).clamp_min(1)[:, None, None]
        err = (way - y).square()
        miss = ((err[...,:2].sum(-1) + 1e-4).sqrt() + .1*(err.sum(-1)+1e-4).sqrt()) / far
        weight = torch.linspace(0.3, 1, 8, device=DEV)
        lead = (miss * weight).mean(-1) + miss[..., -1]
        rank = -(b["worth"].masked_fill(~b["mine"], -1e4).div(0.5).softmax(-1) * worth.masked_fill(~b["mine"], -1e4).log_softmax(-1).clamp_min(-50)).sum(-1).mean()
        loss = ((lead * mine).sum(1)/mine.sum(1).clamp_min(1)).mean() + 0.05 * rank
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 200 == 0:
            print(step, f"{time.time() - t0:.0f} s  loss {loss.item():.3f}", flush=True)
    net.eval()

    def predict(ask):
        b = {k: (ask[k][:, -301:] if k.startswith("trail") else ask[k]).to(DEV) for k in USED}
        with torch.autocast("cuda", torch.bfloat16):
            way, worth = net(b)
        return dict(way=way, worth=worth)

    return predict
