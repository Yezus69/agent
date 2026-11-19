import hashlib
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID, K = (15, 20), 64
STICK, NB = 25, 9
NA = STICK + NB
NSC = 8
EFF = 8
BINS = 255
ZD = 64
NMEM = 256
STILL = 12
SIZES = {"S": dict(d=384, layers=6, heads=6), "M": dict(d=768, layers=12, heads=12), "L": dict(d=1024, layers=16, heads=16)}
TRUNK = ("enc.", "inp_a", "inp_s", "inp_f", "blocks.", "norm.", "mem.", "mem_out.")
POLICY = ("pi.", "eff.", "fast_", "rs_pi.", "sw.")
HEADS = POLICY + ("v.", "rs_v.", "reach.", "goal.", "flow.")
SW0 = -1.126
NRS = 3
TB = (0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 85, 113, 150, 200, 300)
NT = len(TB) + 1
GD = 192


def tok(x):
    return (x.float() / 32.0).clamp(-4.0, 4.0)


_VIEW = {}


def view(x):
    if x.device not in _VIEW:
        _VIEW[x.device] = (torch.randn(GRID[0] * GRID[1] * K, 12 * K, generator=torch.Generator().manual_seed(7)) / (12 * K) ** 0.5).to(x.device)
    return F.normalize(F.normalize(tok(x).flatten(-3), dim=-1) @ _VIEW[x.device], dim=-1)


def pad32(p):
    p = torch.as_tensor(p)
    bits = p[..., 1:1 + NB]
    return torch.cat([F.one_hot(p[..., 0].long(), STICK).float(), F.pad(((bits > 0) & (bits != 255)).float(), (0, NB - bits.shape[-1]))], -1)


def eff_of(a):
    bits = a[..., 1:1 + NB]
    b = F.pad(((bits > 0) & (bits != 255)).float(), (0, NB - bits.shape[-1], EFF - 1, 0))
    return b.unfold(-2, EFF, 1).transpose(-1, -2).flatten(-2)


def policy(logits):
    p = 0.99 * logits[..., :STICK].float().softmax(-1) + 0.01 / STICK
    b = 0.98 * torch.sigmoid(logits[..., STICK:NA].float()) + 0.01
    return p, b, 0.98 * torch.sigmoid(logits[..., NA].float()) + 0.01


def probs(logits):
    p, b, s = policy(logits)
    return torch.cat([p, b, s[..., None]], -1)


def pad_logp(p, b, a):
    s, bits = a[..., 0].long(), a[..., 1:1 + NB]
    b = b[..., :bits.shape[-1]]
    bit_lp = torch.where(bits > 0, b.clamp(min=1e-6).log(), (1 - b).clamp(min=1e-6).log())
    return p.clamp(min=1e-6).log().gather(-1, s.unsqueeze(-1)).squeeze(-1) + bit_lp.masked_fill(bits == 255, 0).sum(-1)


def choice_logp(p, b, s, a, sw, repeat):
    draw, hold = s.log() + pad_logp(p, b, a), (1 - s).log()
    lp = torch.where(sw, draw, hold)
    return lp if repeat is None else torch.where(repeat, torch.logaddexp(draw, hold), lp)


def logp(logits, a, sw, repeat=None):
    return choice_logp(*policy(logits), a, sw, repeat)


def switch_of(pp):
    return (pp[..., -1].float() if pp.shape[-1] in (STICK + 8, NA + 1) else torch.full(pp.shape[:-1], 0.25, device=pp.device)).clamp(1e-6, 1 - 1e-6)


def logp_probs(pp, a, sw, repeat=None):
    buttons = 7 if pp.shape[-1] in (STICK + 7, STICK + 8) else NB
    return choice_logp(pp[..., :STICK].float(), pp[..., STICK:STICK + buttons].float(), switch_of(pp), a[..., :1 + buttons], sw, repeat)


def sample(logits, gen=None, buttons=NB):
    p, b, s = policy(logits)
    stick = torch.multinomial(p.reshape(-1, STICK), 1, generator=gen).reshape(p.shape[:-1])
    bits = F.pad(torch.bernoulli(b[..., :buttons], generator=gen), (0, NB - buttons))
    return torch.cat([stick.unsqueeze(-1), bits.long()], -1).to(torch.uint8), torch.bernoulli(s, generator=gen).bool()


def entropy(logits, known=1):
    p, b, s = policy(logits)
    hp = -(p * p.log()).sum(-1) - (known * (b * b.log() + (1 - b) * (1 - b).log())).sum(-1)
    return -(s * s.log() + (1 - s) * (1 - s).log()) + s * hp


def kl_probs(pp, logits, known=1):
    buttons = 7 if pp.shape[-1] in (STICK + 7, STICK + 8) else NB
    p0, b0, s0 = pp[..., :STICK].float().clamp(min=1e-6), pp[..., STICK:STICK + buttons].float().clamp(1e-6, 1 - 1e-6), switch_of(pp)
    p1, b1, s1 = policy(logits)
    b1 = b1[..., :buttons]
    if torch.is_tensor(known):
        known = known[..., :buttons]
    kp = (p0 * (p0.log() - p1.log())).sum(-1) + (known * (b0 * (b0.log() - b1.log()) + (1 - b0) * ((1 - b0).log() - (1 - b1).log()))).sum(-1)
    return s0 * (s0.log() - s1.log()) + (1 - s0) * ((1 - s0).log() - (1 - s1).log()) + s0 * kp


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


class TwoHot(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("bins", torch.linspace(-20.0, 20.0, BINS))

    def mean(self, logits):
        return symexp((logits.float().softmax(-1) * self.bins).sum(-1))

    def loss(self, logits, x):
        x = symlog(x.float()).clamp(-20.0, 20.0)
        i = torch.bucketize(x, self.bins).clamp(1, BINS - 1)
        lo, hi = self.bins[i - 1], self.bins[i]
        w = ((x - lo) / (hi - lo)).clamp(0.0, 1.0)
        logp = logits.float().log_softmax(-1)
        lower = logp.gather(-1, (i - 1).unsqueeze(-1)).squeeze(-1)
        upper = logp.gather(-1, i.unsqueeze(-1)).squeeze(-1)
        return -((1 - w) * lower + w * upper)


def discounted_sum(values, discount):
    width = 1
    while width < values.shape[1]:
        values = torch.cat((values[:, :-width] + discount[:, :-width] * values[:, width:], values[:, -width:]), dim=1)
        discount = torch.cat((discount[:, :-width] * discount[:, width:], discount[:, -width:]), dim=1)
        width *= 2
    return values


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.dh = h, d // h
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, bias, cache=None):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if cache is not None:
            kc, vc, slot = cache
            kc[:, :, slot] = k[:, :, 0]
            vc[:, :, slot] = v[:, :, 0]
            k, v = kc, vc
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.o(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class Goal(nn.Module):
    def __init__(self, d, width=GD, layers=4, heads=4):
        super().__init__()
        self.patch = nn.Linear(K, width)
        self.pos = nn.Parameter(torch.randn(GRID[0] * GRID[1], width) * 0.02)
        self.side = nn.Parameter(torch.randn(2, width) * 0.02)
        self.cls = nn.Parameter(torch.randn(width) * 0.02)
        self.state = nn.Linear(d, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.time = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, NT))
        self.pad = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, NA + 1))
        self.value = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 1))
        self.held = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, STICK))
        self.shift = nn.Linear(3, width)
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, GRID[0]), torch.linspace(-1, 1, GRID[1]), indexing="ij")
        self.register_buffer("where", torch.stack([xs, ys], -1).reshape(-1, 2), persistent=False)
        for m in (self.pad[-1], self.value[-1], self.held[-1], self.shift):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def encode(self, x, g, h):
        B = x.shape[0]
        ta, tb = tok(x).reshape(B, -1, K), tok(g).reshape(B, -1, K)
        c = F.normalize(ta, dim=-1) @ F.normalize(tb, dim=-1).transpose(1, 2)
        a = self.patch(ta) + self.pos + self.side[0] + self.shift(torch.cat([(c * 20.0).softmax(-1) @ self.where - self.where, c.max(-1, keepdim=True).values], -1))
        b = self.patch(tb) + self.pos + self.side[1]
        z = torch.cat([(self.cls + self.state(h.float()))[:, None], a, b], 1)
        for blk in self.blocks:
            z = blk(z, None)
        return self.norm(z[:, 0])

    def steer(self, z, base):
        sooner = self.held(z).float()
        return sooner - (base[..., :STICK].float().softmax(-1) * sooner).sum(-1, keepdim=True)

    def full(self, x, g, h):
        z = self.encode(x, g, h)
        return self.time(z), self.pad(z), self.value(z).squeeze(-1)

    def forward(self, x, g, h):
        return self.full(x, g, h)[:2]


def field(a, b, where):
    na, nb = F.normalize(tok(a).flatten(1, 2), dim=-1), F.normalize(tok(b).flatten(1, 2), dim=-1)
    c = na @ nb.transpose(1, 2)
    return ((c * 20.0).softmax(-1) - ((na @ na.transpose(1, 2)) * 20.0).softmax(-1)) @ where, (c.max(-1).values - 0.5).clamp(min=0.0)


class Flow(nn.Module):
    def __init__(self, d, width=128):
        super().__init__()
        self.patch, self.state = nn.Linear(K, width), nn.Linear(d, width)
        self.pos = nn.Parameter(torch.randn(GRID[0] * GRID[1], width) * 0.02)
        self.blocks = nn.ModuleList(Block(width, 4) for _ in range(2))
        self.norm = nn.LayerNorm(width)
        self.stick, self.buttons = nn.Embedding(STICK, width), nn.Linear(NB, width)
        self.out = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 2))
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, GRID[0]), torch.linspace(-1, 1, GRID[1]), indexing="ij")
        self.register_buffer("where", torch.stack([xs, ys], -1).reshape(-1, 2), persistent=False)
        self.register_buffer("spread", torch.tensor(0.01))

    def scene(self, x, h):
        z = self.patch(tok(x).flatten(1, 2)) + self.pos + self.state(h.float())[:, None]
        for blk in self.blocks:
            z = blk(z, None)
        return self.norm(z)

    def forward(self, z, stick, buttons):
        return self.out(z + (self.stick(stick) + self.buttons(buttons))[:, None])

    def every(self, z, buttons):
        return self.out(z[:, None] + (self.stick.weight[None] + self.buttons(buttons)[:, None])[:, :, None])

    @torch.no_grad()
    def plan(self, x, g, h, base):
        want, w = field(x, g, self.where)
        z = self.scene(x, h).float()
        err = torch.cat([(((self.every(z[i:i + 32], torch.zeros(len(z[i:i + 32]), NB, device=x.device)) - want[i:i + 32, None]) ** 2).sum(-1) * w[i:i + 32, None]).sum(-1) for i in range(0, len(x), 32)])
        good = -err / w.sum(-1, keepdim=True).clamp(min=1e-3)
        good = good - (base[..., :STICK].float().softmax(-1) * good).sum(-1, keepdim=True)
        return good / self.spread.clamp(min=1e-6) * (w.sum(-1, keepdim=True) > 1.0)


class Net(nn.Module):
    def __init__(self, size="S", ctx=256):
        super().__init__()
        c = SIZES[size]
        d = c["d"]
        self.cfg, self.ctx, self.heads, self.d = {"size": size, "ctx": ctx}, ctx, c["heads"], d
        self.enc = nn.Sequential(nn.Conv2d(K, 128, 3, 1, 1), nn.GELU(), nn.Conv2d(128, 256, 3, 2, 1), nn.GELU(), nn.Conv2d(256, 512, 3, 2, 1), nn.GELU(), nn.Flatten(),
                                 nn.Linear(512 * 4 * 5, d))
        self.inp_a, self.inp_s, self.inp_f = nn.Linear(NA, d), nn.Linear(NSC, d), nn.Parameter(torch.zeros(d))
        self.blocks = nn.ModuleList(Block(d, self.heads) for _ in range(c["layers"]))
        self.norm = nn.LayerNorm(d)
        self.register_buffer("slopes", torch.tensor([2.0 ** (-8.0 * (i + 1) / self.heads) for i in range(self.heads)]))
        self.mem, self.mem_out = nn.GRU(d, NMEM, batch_first=True), nn.Linear(NMEM, d)
        self.pi = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, NA))
        self.eff = nn.Linear(EFF * NB, 512)
        self.fast_w, self.fast_b = nn.Parameter(torch.zeros(NA, d)), nn.Parameter(torch.zeros(NA))
        self.v = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, 2 * BINS))
        self.reach = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, ZD))
        self.rs_pi, self.rs_v = nn.Linear(NRS, 512), nn.Linear(NRS, d)
        self.sw = nn.Linear(512, 1)
        self.goal = Goal(d)
        self.flow = Flow(d)
        nn.init.zeros_(self.sw.weight)
        nn.init.constant_(self.sw.bias, SW0)
        for m in (self.mem_out, self.eff, self.v[-1], self.rs_pi, self.rs_v):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def embed(self, x, a, sc, f):
        B, T = x.shape[:2]
        e = self.enc(tok(x.reshape(B * T, *GRID, K)).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)).view(B, T, -1)
        return e + self.inp_a(pad32(a)) + self.inp_s(sc.float()) + f.float().unsqueeze(-1) * self.inp_f

    def bias(self, T, dev, dtype):
        i = torch.arange(T, device=dev)
        dist = (i[:, None] - i[None, :]).float()
        b = -self.slopes[:, None, None] * dist
        return b.masked_fill((dist < 0) | (dist >= self.ctx), float("-inf")).to(dtype)

    def forward(self, x, a, sc, f):
        z = self.embed(x, a, sc, f)
        bias = self.bias(z.shape[1], z.device, z.dtype)
        for blk in self.blocks:
            z = blk(z, bias)
        return self.norm(z)

    def act(self, h, e, rs=None, res=None):
        if e.shape[-1] == EFF * 7:
            e = F.pad(e.unflatten(-1, (EFF, 7)), (0, NB - 7)).flatten(-2)
        x = self.pi[0](h) + self.eff(e.to(h.dtype))
        if rs is not None:
            x = x + self.rs_pi(rs_feat(rs).to(x.dtype))
        y = self.pi[1](x)
        pad = self.pi[2](y).float() + 4.0 * torch.tanh((h.float() @ self.fast_w.T + self.fast_b) / 4.0)
        out = torch.cat([pad, self.sw(y).float()], -1)
        return out if res is None else out + res.float()

    def critic(self, h, th, rs=None):
        if rs is not None:
            h = h + self.rs_v(rs_feat(rs).to(h.dtype))
        lg = self.v(h).view(*h.shape[:-1], 2, BINS)
        return lg, th.mean(lg).mean(-1)


def rs_feat(rs):
    rs = rs.float()
    return torch.stack([torch.log1p(rs[..., 0]), torch.log1p(rs[..., 1]), torch.log1p((rs[..., 1] - rs[..., 0]).clamp(min=0))], -1)


def weights_hash(state, parts):
    m = hashlib.sha1()
    for k, v in sorted(state.items()):
        if k.startswith(parts):
            if k == "inp_a.weight" and not v[:, STICK + 7:].count_nonzero():
                v = v[:, :STICK + 7]
            m.update(k.encode())
            m.update(v.detach().float().cpu().numpy().tobytes())
    return m.hexdigest()


def trunk_hash(net):
    return weights_hash(net.state_dict(), TRUNK)[:12]


def episode_history(state):
    history = state.get("episode_credit", [])
    return [history | {"result_policy": weights_hash(state["net"], POLICY)}] if isinstance(history, dict) else history


def expand_buttons(name, old, shape, weight=False):
    if old.shape == shape:
        return old
    added = NB - 7
    if name in ("inp_a.weight", "flow.buttons.weight"):
        out = F.pad(old, (0, added))
    elif name == "eff.weight":
        out = F.pad(old.unflatten(-1, (EFF, 7)), (0, added)).flatten(-2)
    elif name in ("pi.2.weight", "pi.2.bias", "fast_w", "fast_b", "goal.pad.2.weight", "goal.pad.2.bias"):
        end = len(old) - 1 if name.startswith("goal.") else len(old)
        fill = -2.75 if weight and name == "pi.2.bias" else 0.0
        out = torch.cat([old[:end], old.new_full((added, *old.shape[1:]), fill), old[end:]])
    else:
        return old
    if out.shape != shape:
        raise ValueError(f"incompatible {name} shape {old.shape} for {shape}")
    return out


def load_adam(opt, saved, net):
    names = {id(p): n for n, p in net.named_parameters()}
    for group, current in zip(saved["param_groups"], opt.param_groups):
        for index, p in zip(group["params"], current["params"]):
            state = saved["state"].get(index, {})
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in state:
                    state[key] = expand_buttons(names[id(p)], state[key], p.shape)
                    if state[key].shape != p.shape:
                        raise ValueError(f"incompatible optimizer state for {names[id(p)]}")
    opt.load_state_dict(saved)


def load_net(path, dev):
    s = torch.load(path, map_location=dev, weights_only=False)
    net = Net(s["cfg"]["size"], ctx=s["cfg"]["ctx"]).to(dev)
    own = net.state_dict()
    keep = {k: expand_buttons(k, v, own[k].shape, weight=True) for k, v in s["net"].items() if k in own}
    keep = {k: v for k, v in keep.items() if own[k].shape == v.shape}
    net.load_state_dict(keep, strict=False)
    missing = [k for k in own if k not in keep]
    if any(k.startswith(TRUNK + ("pi.", "fast_")) for k in missing):
        raise SystemExit(f"{path} does not hold the One trunk and policy: missing {missing}")
    return net.eval(), s, missing


def publish(obj, path):
    path = str(path)
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


class Cache:
    def __init__(self, net, n, dev, dtype=torch.bfloat16):
        L, dh = len(net.blocks), net.d // net.heads
        self.k = torch.zeros(L, n, net.heads, net.ctx, dh, device=dev, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.tick = torch.full((net.ctx,), -10 ** 9, device=dev, dtype=torch.long)
        self.t = 0

    def bias(self, net, dtype):
        age = (self.t - self.tick).float()
        b = -net.slopes[:, None] * age[None]
        return b.masked_fill(age[None] >= net.ctx, float("-inf"))[None, :, None, :].to(dtype)


def mem_cell(net, h, m):
    g = net.mem
    with torch.autocast(h.device.type, enabled=False):
        gi, gh = F.linear(h.float(), g.weight_ih_l0, g.bias_ih_l0), F.linear(m.float(), g.weight_hh_l0, g.bias_hh_l0)
        r, z = torch.sigmoid(gi[..., :NMEM] + gh[..., :NMEM]), torch.sigmoid(gi[..., NMEM:2 * NMEM] + gh[..., NMEM:2 * NMEM])
        return (1 - z) * torch.tanh(gi[..., 2 * NMEM:] + r * gh[..., 2 * NMEM:]) + z * m.float()


def mem_tick(net, h, m):
    return h + net.mem_out(m.to(h.dtype)).to(h.dtype), mem_cell(net, h, m)


@torch.no_grad()
def step(net, cache, x, a, sc, f):
    z = net.embed(x[:, None], a[:, None], sc[:, None], f[:, None])
    slot = cache.t % net.ctx
    cache.tick[slot] = cache.t
    bias = cache.bias(net, z.dtype)
    for l, blk in enumerate(net.blocks):
        z = blk(z, bias, (cache.k[l], cache.v[l], slot))
    cache.t += 1
    return net.norm(z)[:, 0]


class Health(nn.Module):
    def __init__(self, units=8):
        super().__init__()
        self.units = units
        self.register_buffer("gate", torch.zeros(()))
        self.net = nn.Sequential(nn.Conv2d(K, 32, 1), nn.SiLU(), nn.Conv2d(32, 32, 3, 1, 1), nn.SiLU(), nn.Flatten(), nn.Linear(GRID[0] * GRID[1] * 32, 128), nn.LayerNorm(128), nn.SiLU(),
                                 nn.Linear(128, units + 2))

    @torch.no_grad()
    def read(self, x):
        p = self.net((x.float() / 127.0).reshape(-1, *GRID, K).permute(0, 3, 1, 2)).float().softmax(-1)
        conf, lv = p[..., :-1].max(-1)
        return torch.where((p[..., -1] < 0.5) & (conf >= self.gate), lv, torch.full_like(lv, -1))


class Pain:
    def __init__(self, n, hold=3, need=3):
        self.hold, self.need = hold, need
        self.ring, self.ref = np.full((hold, n), -1, np.int16), np.full(n, -1, np.int16)

    def step(self, lv, first, dark):
        first = np.asarray(first, bool)
        self.ring[:, first], self.ref[first] = -1, -1
        self.ring = np.roll(self.ring, 1, 0)
        self.ring[0] = np.where(np.asarray(dark, bool), -1, lv)
        known = self.ring >= 0
        lvl = self.ring[known.argmax(0), np.arange(self.ring.shape[1])]
        same = self.ring == lvl
        stable = known.any(0) & (known.sum(0) >= self.need) & (same | ~known).all(0)
        self.ref = np.where(stable & (self.ref < 0), lvl, self.ref).astype(np.int16)
        drop, up = stable & (lvl < self.ref), stable & (lvl > self.ref)
        lost = np.where(drop, self.ref - lvl, 0).astype(np.int16)
        back = np.where(drop, self.hold - 1 - same[::-1].argmax(0), 0)
        self.ref = np.where(drop | up, lvl, self.ref).astype(np.int16)
        return lost, back


def reach_path(z, smooth=5):
    c = torch.cumsum(F.pad(z.float(), (0, 0, smooth, 0)), 0)
    zb = (c[smooth:] - c[:-smooth]) / torch.clamp(torch.arange(1, len(z) + 1, device=z.device), max=smooth).float()[:, None]
    return (zb - zb[0]).norm(dim=-1)


class Reach:
    def __init__(self, n, dev, smooth=5, cap=36000, gap=0, rare=0, k=10, every=10, tau=0.0, sub=0.0):
        self.n, self.smooth, self.cap, self.gap, self.rare, self.k, self.every, self.tau, self.sub = n, smooth, cap, gap, rare, k, every, tau, sub
        self.cells = [None] * n
        self.last_view, self.cell_views = [None] * n, [set() for _ in range(n)]
        self.hist = [[] for _ in range(n)]
        self.zs = torch.zeros(n, smooth, ZD, device=dev)
        self.z0 = torch.zeros(n, ZD, device=dev)
        self.cnt = np.zeros(n, np.int64)
        self.best = np.zeros(n, np.float32)
        self.d = np.zeros(n, np.float32)
        self.dark = np.zeros(n, np.int64)
        self.L = np.ones(n, np.float32)
        self.A, self.na, self.med, self.calls = torch.zeros(max(rare, 1), ZD, device=dev), 0, 1.0, 0

    def reset(self, i, life=True):
        self.hist[i], self.cnt[i], self.best[i], self.d[i], self.cells[i] = [], 0, 0.0, 0.0, None
        if life:
            self.last_view[i], self.cell_views[i] = None, set()

    @torch.no_grad()
    def rarity(self, z):
        if self.na < 1000:
            return torch.full((len(z),), 1.0 - self.sub, device=z.device)
        A = self.A[:self.na]
        kth = torch.cat([torch.cdist(z[i:i + 32], A).topk(self.k, largest=False).values[:, -1] for i in range(0, len(z), 32)])
        return (kth / self.med).clamp(1.0, 5.0) - self.sub

    @torch.no_grad()
    def remember(self, z):
        if self.na:
            z = z[torch.cat([torch.cdist(z[i:i + 32], self.A[:self.na]).min(-1).values for i in range(0, len(z), 32)]) > 0.05 * self.med]
        for v in z:
            slot = self.na if self.na < self.rare else int(np.random.randint(self.rare))
            self.A[slot] = v
            self.na = min(self.na + 1, self.rare)
        self.calls += 1
        if self.na >= 1000 and self.calls % 200 == 1:
            q = self.A[torch.randint(0, self.na, (256,), device=z.device)]
            self.med = max(1e-3, float(torch.cat([torch.cdist(q[i:i + 32], self.A[:self.na]).topk(self.k + 1, largest=False).values[:, -1] for i in range(0, 256, 32)]).median()))

    @torch.no_grad()
    def step(self, net, h, lit, tokens=None):
        lit = np.asarray(lit, bool)
        if self.gap:
            for i in np.flatnonzero(lit & (self.dark >= self.gap)):
                self.reset(i, life=False)
            self.dark = np.where(lit, 0, self.dark + 1)
        z = net.reach(h.float()).float()
        on = np.flatnonzero(lit)
        gain = np.zeros(self.n, np.float32)
        if not len(on):
            return gain
        idx = torch.as_tensor(on, device=z.device)
        self.zs[idx, torch.as_tensor(self.cnt[on] % self.smooth, device=z.device)] = z[idx]
        self.cnt[on] += 1
        k = torch.as_tensor(np.minimum(self.cnt[on], self.smooth), device=z.device)
        zb = (self.zs[idx] * (torch.arange(self.smooth, device=z.device)[None] < k[:, None])[..., None]).sum(1) / k[:, None].float()
        start = torch.as_tensor(self.cnt[on] == 1, device=z.device)
        self.z0[idx[start]] = zb[start]
        if self.tau > 0:
            if tokens is None:
                raise ValueError("cell coverage requires visible frame tokens")
            for j, i in enumerate(on):
                key = hashlib.blake2b(np.ascontiguousarray(tokens[i]), digest_size=16).digest()
                changed = key != self.last_view[i]
                self.last_view[i] = key
                if self.cells[i] is None:
                    self.cells[i] = zb[j:j + 1].clone()
                    self.d[i] = 0.0
                    self.cell_views[i].add(key)
                    continue
                near = float((self.cells[i] - zb[j]).norm(dim=-1).min())
                self.d[i] = near
                if near > self.tau and changed and key not in self.cell_views[i]:
                    self.cells[i] = torch.cat([self.cells[i], zb[j:j + 1]])
                    self.cell_views[i].add(key)
                    gain[i] = 1.0
                    self.best[i] = len(self.cells[i])
        else:
            d = (zb - self.z0[idx]).norm(dim=-1).cpu().numpy()
            gain[on] = np.maximum(d - self.best[on], 0.0)
            self.d[on] = d
            self.best[on] = np.maximum(self.best[on], d)
        if self.rare:
            self.L[on] = self.rarity(z[idx]).cpu().numpy()
            gain[on] *= self.L[on]
            new = on[self.cnt[on] % self.every == 0]
            if len(new):
                self.remember(z[torch.as_tensor(new, device=z.device)])
        for i in on:
            if len(self.hist[i]) < self.cap:
                self.hist[i].append(h[i].detach().half())
        return gain

    @torch.no_grad()
    def refit(self, net):
        if self.tau > 0:
            return
        for i in range(self.n):
            if not self.hist[i]:
                continue
            z = net.reach(torch.stack(self.hist[i]).float()).float()
            path = reach_path(z, self.smooth)
            self.best[i], self.d[i] = float(path.max()), float(path[-1])
            self.z0[i] = z[0]
            m = min(len(z), self.smooth)
            self.zs[i] = 0.0
            for j in range(m):
                self.zs[i, (self.cnt[i] - m + j) % self.smooth] = z[len(z) - m + j]


TAPE = {"h": None, "pad": ((1 + NB,), np.uint8), "mu": ((NA + 1,), np.float16), "rew": ((), np.float32), "lid": ((), np.int32), "fresh": ((), np.bool_),
        "lit": ((), np.bool_), "cut": ((), np.bool_), "ok": ((), np.bool_), "won": ((), np.int32), "rs": ((2,), np.float16), "ga": ((), np.int32), "gr": ((), np.float32), "gd": ((1 + NB,), np.uint8)}
NG = 2048
SCREEN_FIELDS = ("token_health", "rgb_health", "resource_visible", "first", "progress_gained", "health_lost")


class Tape:
    def __init__(self, path, n=0, d=0, cap=0, create=False, meta=None, ct=0):
        self.path = path
        self.marked = create or os.path.isfile(os.path.join(path, "won.npy"))
        if create:
            self.n, self.d, self.c, self.ct, self.meta = n, d, cap, ct, dict(meta or {})
            self.meta["id"] = os.urandom(16).hex()
            self.meta["objective_counts"] = True
            os.makedirs(path, exist_ok=True)
        else:
            m = json.load(open(os.path.join(path, "meta.json")))
            self.n, self.d, self.c, self.ct, self.meta = m["n"], m["d"], m["cap"], m.get("ct", 0), m.get("meta", {})
        self.screen = None
        if self.meta.get("screen_fields"):
            fields = tuple(self.meta["screen_fields"])
            if fields not in (SCREEN_FIELDS, SCREEN_FIELDS + ("pain_level",)):
                raise ValueError("unsupported screen observation fields")
            self.screen = np.lib.format.open_memmap(os.path.join(path, "screen.npy"), mode="w+" if create else "r",
                                                    dtype=np.int16, shape=(self.c, self.n, len(fields)) if create else None)
        if self.ct:
            mode = "w+" if create else "r"
            for k, shape, dt in (("tok", (self.ct, self.n, *GRID, K), np.int8), ("vw", (self.ct, self.n, 12 * K), np.float16), ("gtok", (NG, *GRID, K), np.int8), ("gid", (NG,), np.int64)):
                setattr(self, k, np.lib.format.open_memmap(os.path.join(path, k + ".npy"), mode=mode, dtype=dt, shape=shape if create else None))
            if create:
                self.gid[:] = -1
        for k, spec in TAPE.items():
            shape, dt = ((self.d,), np.float16) if spec is None else spec
            f = os.path.join(path, k + ".npy")
            if not create and not os.path.exists(f):
                setattr(self, k, np.full((self.c, self.n) + shape, {"ga": -1, "gd": 255, "mu": np.nan}.get(k, 0), dt))
                continue
            setattr(self, k, np.lib.format.open_memmap(f, mode="w+" if create else "r", dtype=dt, shape=(self.c, self.n) + shape if create else None))
        self.head = np.lib.format.open_memmap(os.path.join(path, "head.npy"), mode="w+" if create else "r", dtype=np.int64, shape=(1 + n,) if create else None)
        if create:
            self.ok[:] = False
            self.ga[:] = -1
            with open(os.path.join(path, "meta.tmp"), "w") as f:
                json.dump({"n": n, "d": d, "cap": cap, "ct": ct, "meta": self.meta}, f)
            os.replace(os.path.join(path, "meta.tmp"), os.path.join(path, "meta.json"))

    @property
    def t(self):
        return int(self.head[0])

    @property
    def key(self):
        return self.meta.get("id", os.path.realpath(self.path))

    def ready(self, lag):
        if len(self.head) == 1:
            return np.full(self.n, self.t - lag, np.int64)
        return np.minimum(self.t - lag, self.head[1:])

    def live(self, t):
        return max(0, self.t - self.c + 1) <= t <= self.t

    def open(self, t):
        k = t % self.c
        self.rew[k], self.cut[k], self.ok[k], self.gr[k], self.ga[k], self.gd[k] = 0.0, False, True, 0.0, -1, 255
        self.won[k] = False
        if self.screen is not None:
            self.screen[k] = -1
            self.screen[k, :, 4:6] = 0

    def pay(self, t, i, v, objective=False, progress=0, lost=0):
        if self.live(t):
            self.rew[t % self.c, i] += v
            if objective:
                self.won[t % self.c, i] = -1 if isinstance(objective, (bool, np.bool_)) else int(objective)
            if self.screen is not None and (progress or lost):
                self.screen[t % self.c, i, 4:6] += (progress, lost)
            return True
        return False

    def awards(self, rows, i, pay):
        k = rows % self.c
        return self.won[k, i] != 0 if self.marked else (pay > 0) & (self.rew[k, i] >= pay * 0.5)

    def end(self, a, t, i):
        if not self.live(a):
            return False
        self.cut[a % self.c, i] = True
        if t > a:
            rows = np.arange(a + 1, t) % self.c
            self.ok[rows[self.lid[rows, i] == self.lid[a % self.c, i]], i] = False
        return True

    def arrive(self, t, i, v):
        if self.live(t):
            self.gr[t % self.c, i] += v

    def assign(self, gid, tokens):
        self.gid[gid % NG] = -1
        self.gtok[gid % NG] = tokens
        self.gid[gid % NG] = gid

    def fill(self, t, h, pad, mu, fresh, lit, lid, received, rs, tok=None, vw=None, ga=None, gd=None, settled=None, readings=None, pain_level=None):
        k = t % self.c
        self.ok[k] &= received
        self.h[k], self.pad[k], self.mu[k], self.fresh[k], self.lit[k], self.lid[k], self.rs[k] = h, pad, mu, fresh, lit, lid, rs
        if self.screen is not None and readings is not None:
            self.screen[k, :, :4] = readings
            if pain_level is not None:
                self.screen[k, :, 6] = pain_level
        if ga is not None:
            self.ga[k] = ga
        if gd is not None:
            self.gd[k] = gd
        if self.ct and tok is not None:
            self.tok[t % self.ct], self.vw[t % self.ct] = tok, vw
        self.head[1:] = t + 1 if settled is None else settled
        self.head[0] = t + 1


def replay_row(key, x):
    if key in ("pad", "pads", "gd") and x.shape[-1] == 8:
        return np.concatenate((x, np.full((*x.shape[:-1], NB - 7), 255, x.dtype)), -1)
    if key == "mu" and x.shape[-1] < NA + 1:
        n = x.shape[-1]
        if n not in (STICK + 7, STICK + 8, NA):
            raise ValueError(f"unknown behavior policy width {n}")
        out = np.full((*x.shape[:-1], NA + 1), 0.5, x.dtype)
        width = NA if n == NA else STICK + 7
        out[..., :width] = x[..., :width]
        out[..., -1] = x[..., -1] if n == STICK + 8 else 0.25
        return out
    if key == "ef" and x.shape[-1] == EFF * 7:
        h = x.reshape(*x.shape[:-1], EFF, 7)
        return np.concatenate((h, np.zeros((*h.shape[:-1], NB - 7), x.dtype)), -1).reshape(*x.shape[:-1], EFF * NB)
    return x


def stack_replay(out):
    return {k: np.stack([replay_row(k, x) for x in rows]) for k, rows in out.items()}


def tape_windows(tapes, rng, B, T, P=EFF, lag=400):
    spans = []
    for tp in tapes:
        lo, hi = max(0, tp.t - tp.c + 1) + P, tp.ready(lag) - T - 1
        spans.append((lo, hi, np.maximum(hi - lo, 0)))
    w = np.array([s[2].sum() for s in spans], np.float64)
    if w.sum() <= 0:
        return None
    out = {k: [] for k in TAPE}
    for j in rng.choice(len(tapes), size=B, p=w / w.sum()):
        tp, (lo, hi, width) = tapes[j], spans[j]
        if (hi == hi[0]).all():
            s, b = int(rng.integers(lo, hi[0])), int(rng.integers(tp.n))
        else:
            b = int(rng.choice(tp.n, p=width / width.sum()))
            s = int(rng.integers(lo, hi[b]))
        rows = np.arange(s - P, s + T + 1) % tp.c
        for k in TAPE:
            out[k].append(getattr(tp, k)[rows, b])
    return stack_replay(out)


def returns(rew, cut, lid, gamma, ok=None):
    R, acc = np.zeros(len(rew), np.float32), 0.0
    for t in range(len(rew) - 1, -1, -1):
        if t == len(rew) - 1 or cut[t] or lid[t + 1] != lid[t] or (ok is not None and not ok[t]):
            acc = 0.0
        else:
            acc = rew[t + 1] + gamma * acc
        R[t] = acc
    return R


def bootstrap_panel(tapes, gamma, lag):
    if not 0 <= gamma <= 1:
        raise ValueError("adaptive bootstrap requires gamma in [0, 1]")
    horizon = int(np.ceil(np.log(.01) / np.log(gamma))) if 0 < gamma < 1 else 1
    rng = np.random.default_rng(492017)
    bodies = []
    for tp in sorted(tapes, key=lambda tape: tape.key):
        lo = max(0, tp.t - tp.c + 1)
        for b, hi in enumerate(tp.ready(0 if len(tp.head) > 1 else lag)):
            if hi - lo > horizon and (len(tp.head) > 1 or lag > 0):
                bodies.append((tp, b, lo, int(hi)))
    if len(bodies) > 64:
        bodies = [bodies[i] for i in sorted(rng.choice(len(bodies), 64, replace=False))]
    samples = []
    for tp, b, lo, hi in bodies:
        rows = np.arange(lo, hi) % tp.c
        cut, lid, ok = tp.cut[rows, b], tp.lid[rows, b], tp.ok[rows, b]
        end = len(rows) - horizon
        if gamma == 1:
            closed = np.flatnonzero(cut | ~ok | np.r_[lid[:-1] != lid[1:], False])
            end = int(closed[-1]) + 1 if len(closed) else 0
        eligible = np.flatnonzero(tp.lit[rows[:end], b] & ok[:end] & ~cut[:end])
        if len(eligible):
            pick = rng.choice(eligible, min(96, len(eligible)), replace=False)
            target = returns(tp.rew[rows, b], cut, lid, gamma, ok)[pick]
            h, rs = tp.h[rows[pick], b], tp.rs[rows[pick], b]
            kept = lo + pick >= tp.t - tp.c + 1
            if kept.any():
                samples.append((h[kept], rs[kept], target[kept]))
    return tuple(np.concatenate(column) for column in zip(*samples, strict=True)) if samples else None


@torch.no_grad()
def fit_bootstrap(net, th, panel):
    h, rs, target = panel
    dev = next(net.parameters()).device
    h, rs = (torch.as_tensor(v, device=dev).float() for v in (h, rs))
    with torch.autocast(dev.type, enabled=False):
        v = torch.cat([net.critic(x, th, z)[1] for x, z in zip(h.split(1024), rs.split(1024), strict=True)]).double().cpu().numpy()
    y = target.astype(np.float64)
    finite = np.isfinite(v) & np.isfinite(y)
    if not finite.any():
        return None
    v, y = v[finite], y[finite]
    centered = v - v.mean()
    slope = float(np.clip(np.dot(centered, y - y.mean()) / max(1e-8, centered @ centered), 0., 1.))
    return slope, float(y.mean() - slope * v.mean())


class Vault:
    def __init__(self, k=32, longest=4000):
        self.k, self.longest, self.lives = k, longest, []

    def offer(self, score, life, peak=0):
        award = "event" in life
        count = life.get("objective_count", 0) if award else 0
        limit = 1 if count else self.k
        slots = [i for i, (_, old) in enumerate(self.lives) if ("event" in old) == award and old.get("objective_count", 0) == count]
        if self.k <= 0:
            return False
        start = max(0, min(peak - self.longest // 2, len(life["h"]) - self.longest))
        rows = slice(start, start + self.longest)
        h, pad = life["h"][rows], life["pad"][rows]
        if award:
            priority = hashlib.blake2b(h[-2:].tobytes() + pad[-2:].tobytes(), digest_size=8).digest()
        if not award and len(slots) >= self.k and score <= self.lives[slots[-1]][0]:
            return False
        for i in slots:
            old_score, old = self.lives[i]
            if award:
                if life["event"] is not None and old["event"] is not None:
                    if life["event"] == old["event"]:
                        return False
                elif np.array_equal(old["h"][-2:], h[-2:]) and np.array_equal(old["pad"][-2:], pad[-2:]):
                    if old["event"] is None:
                        old["event"] = life["event"]
                    return False
                continue
            if old["h"].shape == h.shape and np.array_equal(old["h"][:1], h[:1]) and np.array_equal(old["pad"], pad) and np.array_equal(old["h"], h):
                if old_score >= score:
                    return False
                self.lives.pop(i)
                break
        else:
            if len(slots) >= limit:
                worst = min(slots, key=lambda i: self.lives[i][1]["priority"]) if award else slots[-1]
                if award and priority <= self.lives[worst][1]["priority"]:
                    return False
                self.lives.pop(worst)
        clip = {key: v[rows].copy() for key, v in life.items() if key in TAPE or key == "ret"}
        if award:
            clip["event"], clip["priority"] = life["event"], priority
            if count:
                clip["objective_count"] = count
        self.lives.append((float(score), clip))
        self.lives.sort(key=lambda x: -x[0])
        return True

    def record(self, tape, body, lo, end, gamma, pay, award=False):
        if award:
            lo = max(lo, end - self.longest + 1)
        rows = np.arange(lo, end + 1)
        if award:
            lids = tape.lid[rows % tape.c, body]
            earlier = np.flatnonzero(lids != lids[-1])
            if len(earlier):
                rows = rows[max(0, earlier[-1] + 1 - EFF):]
                lo = int(rows[0])
        marked = tape.awards(rows, body, pay)
        if not award and marked.any():
            return False
        k = rows % tape.c
        life = {key: getattr(tape, key)[k, body] for key in TAPE}
        oldest = max(0, tape.t - tape.c + 1)
        if oldest > end:
            return False
        if lo < oldest:
            life = {key: value[oldest - lo:] for key, value in life.items()}
            marked, lo = marked[oldest - lo:], oldest
        if award:
            life["event"] = (tape.key, int(body), int(end))
            before = life["lid"] != life["lid"][-1]
            if lo > 0:
                before[:EFF] = True
            life["ok"][before], life["lit"][before] = False, False
        if not tape.meta.get("objective_counts"):
            life["won"] = -marked.astype(np.int32)
        elif award:
            life["objective_count"] = max(0, int(life["won"][-1]))
        life["ret"] = returns(life["rew"], life["cut"], life["lid"], gamma, life["ok"])
        peak = int(np.argmax(life["ret"]))
        accepted = self.offer(float(life["ret"][peak]) + 100 * award, life, end - lo if award else peak)
        return life.get("event", True) if accepted else False

    def windows(self, rng, B, T, P=EFF, recent=()):
        awards = [l for _, l in self.lives if "event" in l and len(l["h"]) >= 2]
        ok = [l for _, l in self.lives if len(l["h"]) >= P + T + 1] + [l for l in awards if len(l["h"]) < P + T + 1]
        if not ok:
            return None
        out = {key: [] for key in tuple(TAPE) + ("ret",)}
        latest = [l for l in awards if l["event"] in recent]
        for j in range(B):
            target = j < len(latest) or (bool(awards) and rng.random() < 0.5)
            pool = [latest[j]] if j < len(latest) else awards if target else ok
            l = pool[rng.integers(len(pool))]
            n = len(l["h"])
            s = max(0, n - T - 1) if target or n < P + T + 1 else int(rng.integers(P, n - T))
            rows = np.arange(s - P, s + T + 1)
            idx = rows.clip(0, n - 1)
            missing = (rows < 0) | (rows >= n)
            for key in out:
                if s >= P and s + T < n:
                    value = l[key][s - P:s + T + 1]
                else:
                    value = l[key][idx]
                    value[missing] = {"lid": -1, "cut": True, "ga": -1, "gd": 255}.get(key, 0)
                out[key].append(value)
        return stack_replay(out)


@torch.no_grad()
def vtrace(v, r, disc, rho, lam=0.95, rho_bar=1.0, c_bar=1.0):
    rc, cc = rho.clamp(max=rho_bar), lam * rho.clamp(max=c_bar)
    delta = rc * (r + disc * v[:, 1:] - v[:, :-1])
    vs = v[:, :-1] + discounted_sum(delta, disc * cc)
    return vs, r + disc * torch.cat([vs[:, 1:], v[:, -1:]], 1) - v[:, :-1]


def parts(net, th, bt, P, gamma, executed_credit=False):
    h, pad = bt["h"].float(), bt["pad"]
    if pad.shape[-1] == 8:
        pad = F.pad(pad, (0, NB - 7), value=255)
    T = h.shape[1] - P - 1
    bits = ((pad[..., 1:] > 0) & (pad[..., 1:] != 255)).float()
    ef = bits.unfold(1, EFF, 1)[:, P - EFF:P - EFF + T].transpose(-1, -2).flatten(-2)
    rs = bt["rs"].float() if "rs" in bt else torch.zeros(*h.shape[:2], 2, device=h.device)
    lg = net.act(h[:, P:P + T], ef, rs[:, P:P + T])
    vlg, v = net.critic(h[:, P:], th, rs[:, P:])
    a = pad[:, P:P + T]
    lid, cut = bt["lid"], bt["cut"]
    same = lid[:, P + 1:P + T + 1] == lid[:, P:P + T]
    sw = bt["fresh"][:, P:P + T]
    repeat = None
    if executed_credit:
        prev = slice(P - 1, P + T - 1)
        repeat = (a == pad[:, prev]).all(-1) & (lid[:, P:P + T] == lid[:, prev]) & bt["ok"][:, prev] & ~cut[:, prev]
        if bt["mu"].shape[-1] in (STICK + 8, NA + 1):
            s = bt["mu"][:, P:P + T, -1]
            repeat &= torch.isnan(s) | ((s > 0) & (s < 1))
    return dict(ef=ef, rs=rs[:, P:P + T], lg=lg, vlg=vlg, v=v, a=a, sw=sw, repeat=repeat, lp=logp(lg, a, sw, repeat), f=bt["lit"][:, P:P + T],
                valid=bt["ok"][:, P:P + T] & ~cut[:, P:P + T] & same, r=bt["rew"][:, P + 1:P + T + 1].float() * same,
                disc=gamma * (same & ~cut[:, P + 1:P + T + 1]).float())


def policy_credit(adv, mask, shuffle):
    if shuffle:
        adv = adv.clone()
        values = adv[mask]
        adv[mask] = values[torch.randperm(len(values), device=values.device)]
    return adv


def rl_loss(net, prior, th, bt, P, gamma=0.995, lam=0.95, scale=1.0, ent_w=3e-3, kl_w=0.02, adv_sd=1.0, executed_credit=False, shuffle=False, bootstrap=None):
    q = parts(net, th, bt, P, gamma, executed_credit)
    mu = bt["mu"][:, P:P + q["lp"].shape[1]]
    logged = torch.isfinite(mu).all(-1) & (mu[..., :STICK].sum(-1) > 0)
    q["valid"] = q["valid"] & logged
    lmu = logp_probs(mu, q["a"], q["sw"], q["repeat"])
    rho = torch.where(logged, (q["lp"].detach() - lmu).clamp(max=20).exp(), 0.0)
    vs, adv = vtrace(q["v"].detach(), q["r"], q["disc"], rho * q["valid"], lam)
    vm, dm = q["valid"].float(), (q["valid"] & q["f"]).float()
    nv, nd = vm.sum().clamp(min=1.0), dm.sum().clamp(min=1.0)
    l_v = ((th.loss(q["vlg"][:, :-1, 0], vs) + th.loss(q["vlg"][:, :-1, 1], vs)) * vm).sum() / nv
    actor_adv = adv
    if bootstrap is not None:
        v = bootstrap["slope"] * q["v"].detach() + bootstrap["intercept"]
        _, actor_adv = vtrace(v, q["r"], q["disc"], rho * q["valid"], lam)
    credit = policy_credit(actor_adv, dm.bool(), shuffle)
    l_pg = -(rho.clamp(max=1.0) * (credit / adv_sd) * q["lp"] * dm).sum() / nd
    known = q["a"][..., 1:] != 255
    ent = entropy(q["lg"], known)
    with torch.no_grad():
        p0 = probs(prior.act(bt["h"][:, P:P + q["lp"].shape[1]].float(), q["ef"], q["rs"]))
    kl = kl_probs(p0, q["lg"], known)
    l_ent, l_kl = -(ent * dm).sum() / nd, (kl * dm).sum() / nd
    loss = l_v + l_pg + ent_w * l_ent + kl_w * l_kl
    with torch.no_grad():
        ps = policy(q["lg"])[0]
        st = {"v_loss": float(l_v), "pg": float(l_pg), "ent": float((ent * dm).sum() / nd), "kl": float(l_kl), "rho_mean": float((rho * dm).sum() / nd),
              "v_mean": float((q["v"][:, :-1] * vm).sum() / nv), "vs_max": float(vs.max()), "r_sum": float((q["r"] * vm).sum()),
              "p_still": float((ps[..., STILL] * dm).sum() / nd), "decisions": float(dm.sum()), "adv_sd_batch": float(adv[dm > 0].std()) if int(dm.sum()) > 1 else 0.0}
    return loss, st, vs.detach(), q["valid"]


def sil_loss(net, th, bt, P, scale=1.0, executed_credit=False, shuffle=False):
    q = parts(net, th, bt, P, 1.0, executed_credit)
    R = bt["ret"][:, P:P + q["lp"].shape[1]].float()
    gap = (R - q["v"][:, :-1].detach()).clamp(min=0.0)
    credit = policy_credit(gap, q["valid"] & q["f"], shuffle)
    dm, vm = (q["valid"] & q["f"] & (credit > 0)).float(), (q["valid"] & (gap > 0)).float()
    l_pi = -(credit / scale * q["lp"] * dm).sum() / dm.sum().clamp(min=1.0)
    l_v = ((th.loss(q["vlg"][:, :-1, 0], R) + th.loss(q["vlg"][:, :-1, 1], R)) * vm).sum() / vm.sum().clamp(min=1.0)
    return l_pi + 0.5 * l_v, {"sil_pi": float(l_pi.detach()), "sil_v": float(l_v.detach()), "sil_rows": float(dm.sum())}


def next_lit(lit, lid):
    B, T = lit.shape
    idx = torch.arange(T, device=lit.device).expand(B, T)
    at = torch.flip(torch.cummin(torch.flip(torch.where(lit, idx, torch.full_like(idx, T)), [1]), 1).values, [1])
    nxt = torch.cat([at[:, 1:], torch.full_like(at[:, :1], T)], 1)
    ok = lit & (nxt < T)
    nxt = nxt.clamp(max=T - 1)
    return nxt, ok & (lid.gather(1, nxt) == lid)


def reach_loss(net, bt, lam, D=1000.0, S=100.0, eps2=0.01):
    h, lid, lit = bt["h"].float(), bt["lid"], bt["lit"]
    z = net.reach(h)
    nxt, near = next_lit(lit, lid)
    dt = (z.gather(1, nxt[..., None].expand_as(z)) - z).norm(dim=-1)[near]
    viol = F.relu(dt - 1.0).pow(2).mean() if len(dt) else z.sum() * 0
    zf = z[lit]
    if not len(zf):
        return z.sum() * 0, 0.0, {"reach_pair": 0.0, "reach_step": 0.0, "reach_viol": 0.0}
    dr = (zf - zf[torch.randperm(len(zf), device=zf.device)]).norm(dim=-1)
    loss = S * F.softplus((D - dr) / S).mean() + lam * viol
    return loss, float(viol.detach()), {"reach_pair": float(dr.detach().median()), "reach_step": float(dt.detach().mean()) if len(dt) else 0.0, "reach_viol": float(viol.detach())}


def time_quantile(logits, q=0.5):
    c = logits.float().softmax(-1)[..., :-1].cumsum(-1)
    edges = torch.tensor(TB, device=logits.device, dtype=torch.float32)
    return torch.where(c[..., -1] < q, torch.full(c.shape[:-1], 2.0 * TB[-1], device=logits.device), edges[(c >= q).float().argmax(-1)])


def first_hit(vw, goal, theta):
    c = np.asarray(vw, np.float32) @ np.asarray(goal, np.float32)
    hit = np.flatnonzero(c >= theta)
    return int(hit[0]) if len(hit) else -1


def chunk_logp(logits, bt):
    if "pads" not in bt:
        return logp(logits, bt["pad"], bt["fresh"])
    p, b, _ = policy(logits)
    H, m = bt["pads"].shape[1], bt["pm"].float()
    return (pad_logp(p[:, None].expand(-1, H, -1), b[:, None].expand(-1, H, -1), bt["pads"]) * m).sum(1) / m.sum(1).clamp(min=1.0)


def goal_action_logp(p, b, s, pad, fresh, clock):
    timing = torch.where(fresh, s, 1 - s).clamp_min(1e-6).log()
    return torch.where(fresh, pad_logp(p, b, pad), 0.0) + torch.where(clock, 0.0, timing)


def goal_loss(net, bt, beta=1.0):
    z = net.goal.encode(bt["x"], bt["g"], bt["h"])
    tl, res = net.goal.time(z), net.goal.pad(z)
    with torch.no_grad():
        base = net.act(bt["h"].float(), bt["ef"], bt["rs"])
    j = bt["j"].float()
    y = torch.bucketize(j, torch.tensor(TB, device=j.device, dtype=torch.float32))
    w = bt["w"].float()
    l_t = (F.cross_entropy(tl.float(), y, reduction="none") * w).sum() / w.sum().clamp(min=1.0)
    pos = (bt["j"] >= 1) & (bt["j"] <= TB[-1])
    clock = bt.get("clock", torch.ones_like(bt["fresh"]))
    choice = bt["pad"], bt["fresh"], clock
    lp, lp0 = (goal_action_logp(*policy(lg), *choice) for lg in (base + res.float(), base))
    with torch.no_grad():
        wt = torch.exp((beta * (time_quantile(tl) - j) / j.clamp(min=4.0)).clamp(-2.0, 2.0)) * (pos & (bt["fresh"] | ~clock))
    l_p = -(wt * lp).sum() / wt.sum().clamp(min=1e-6)
    n = pos.float().sum().clamp(min=1.0)
    st = {"goal_time": float(l_t.detach()), "goal_pad": float(l_p.detach()), "goal_gain": float(((lp - lp0).detach() * pos).sum() / n), "goal_pos": float(pos.float().mean()),
          "goal_acc": float(((tl.argmax(-1) - y).abs() <= 1).float().mean()), "goal_res": float(res.detach().float().abs().mean())}
    return l_t + l_p, st


@torch.no_grad()
def goal_gain(net, bt):
    pos = (bt["j"] >= 1) & (bt["j"] <= TB[-1])
    base = net.act(bt["h"].float(), bt["ef"], bt["rs"])
    choice = bt["pad"], bt["fresh"], bt.get("clock", torch.ones_like(bt["fresh"]))
    lp0 = goal_action_logp(*policy(base), *choice)
    perm = torch.randperm(len(pos), device=pos.device)
    out = {}
    for name, g in (("real", bt["g"]), ("swapped", bt["g"][perm])):
        tl, res = net.goal(bt["x"], g, bt["h"])
        out[name] = float(((goal_action_logp(*policy(base + res.float()), *choice) - lp0) * pos).sum() / pos.float().sum().clamp(min=1.0))
        out[name + "_time"] = float(time_quantile(tl)[pos].mean()) if bool(pos.any()) else 0.0
    out["true_time"] = float(bt["j"].float()[pos].mean()) if bool(pos.any()) else 0.0
    return out


def goal_pairs(tapes, rng, B, theta, lag=400, far=0.25, H=8):
    keys = ("x", "g", "h", "ef", "rs", "pad", "fresh", "clock", "j", "w", "pads", "pm")
    out, tries = {k: [] for k in keys}, 0
    tapes = [tp for tp in tapes if tp.ct]
    while tapes and len(out["j"]) < B and tries < 30 * B:
        tries += 1
        tp = tapes[int(rng.integers(len(tapes)))]
        lo, hi = max(tp.t - tp.ct + 128, EFF + 1), tp.t - lag
        if hi - lo < 64:
            continue
        b, t = int(rng.integers(tp.n)), int(rng.integers(lo, hi - 2))
        cross = rng.random() < far
        k = TB[-1] if cross else int(rng.integers(1, 31)) if rng.random() < 0.5 else int(np.exp(rng.uniform(np.log(30.0), np.log(float(TB[-1])))))
        rows = np.arange(t, min(t + k, hi - 1) + 1)
        rc = rows % tp.c
        life = tp.lid[rc, b]
        bad = (life != life[0]) | ~tp.lit[rc, b] | ~tp.ok[rc, b] | np.r_[False, tp.cut[rc[:-1], b]]
        if bad[0]:
            continue
        if bad.any():
            rows = rows[:int(np.argmax(bad))]
        if len(rows) < 2:
            continue
        vw = np.array(tp.vw[rows % tp.ct, b], np.float32)
        if cross:
            tq = tapes[int(rng.integers(len(tapes)))]
            if tq.t - lag - max(tq.t - tq.ct + 128, 1) < 64:
                continue
            b2, t2 = int(rng.integers(tq.n)), int(rng.integers(max(tq.t - tq.ct + 128, 1), tq.t - lag))
            if not tq.lit[t2 % tq.c, b2] or (tq is tp and b2 == b and tq.lid[t2 % tq.c, b2] == life[0]):
                continue
            gv, g = np.array(tq.vw[t2 % tq.ct, b2], np.float32), np.array(tq.tok[t2 % tq.ct, b2])
            if t2 <= tq.t - tq.ct:
                continue
        else:
            gv, g = vw[-1], np.array(tp.tok[rows[-1] % tp.ct, b])
        j = first_hit(vw, gv, theta)
        if j < 0 and len(rows) <= TB[-1]:
            continue
        k0, jj = t % tp.c, 999 if j < 0 else j
        prev, nxt = np.arange(t - EFF, t) % tp.c, np.arange(t, t + H)
        pm = np.cumprod((np.arange(H) < min(jj, len(rows))) & (nxt <= rows[-1])).astype(bool)
        item = (("x", np.array(tp.tok[t % tp.ct, b])), ("g", g), ("h", np.array(tp.h[k0, b])), ("ef", (tp.pad[prev, b, 1:1 + NB] > 0).astype(np.float32).reshape(-1)), ("rs", np.array(tp.rs[k0, b])),
                ("pad", np.array(tp.pad[k0, b])), ("fresh", np.array(tp.fresh[k0, b])), ("clock", tp.mu.shape[-1] not in (STICK + 8, NA + 1) or not 0 < tp.mu[k0, b, -1] < 1),
                ("j", np.array(jj)), ("w", np.array(0.3 if j < 0 else 1.0)), ("pads", np.array(tp.pad[nxt % tp.c, b])), ("pm", pm))
        if t - EFF <= tp.t - tp.ct:
            continue
        for key, v in item:
            out[key].append(v)
    return stack_replay(out) if len(out["j"]) >= B // 2 else None


def goal_windows(tapes, rng, B, T, lag=400):
    keys = ("x", "g", "h", "ef", "rs", "pad", "fresh", "mu", "gr", "m", "cut", "gd")
    out, tries = {k: [] for k in keys}, 0
    tapes = [tp for tp in tapes if tp.ct and tp.mu.shape[-1] in (STICK + 8, NA + 1)]
    while tapes and len(out["m"]) < B and tries < 8:
        tries += 1
        tp = tapes[int(rng.integers(len(tapes)))]
        lo, hi = max(tp.t - tp.ct + 128, EFF + 1), tp.t - lag - T
        if hi - lo < 64:
            continue
        bs, ts = rng.integers(tp.n, size=256 * B), rng.integers(lo, hi, size=256 * B)
        ga0 = tp.ga[ts % tp.c, bs]
        for i in np.flatnonzero((ga0 >= 0) & tp.ok[ts % tp.c, bs])[:B - len(out["m"])]:
            b, t, gid = int(bs[i]), int(ts[i]), int(ga0[i])
            g = np.array(tp.gtok[gid % NG])
            if int(tp.gid[gid % NG]) != gid:
                continue
            rows = np.arange(t, t + T + 1)
            rc = rows % tp.c
            cut = np.array(tp.cut[rc, b])
            m = np.cumprod((tp.ga[rc, b] == gid) & tp.ok[rc, b] & ~np.r_[False, cut[:-1]]).astype(bool)
            allp = (tp.pad[np.arange(t - EFF, t + T + 1) % tp.c, b, 1:1 + NB] > 0).astype(np.float32)
            ef = np.stack([allp[q:q + EFF].reshape(-1) for q in range(T + 1)])
            item = (("x", np.array(tp.tok[rows % tp.ct, b])), ("g", g), ("h", np.array(tp.h[rc, b])), ("ef", ef), ("rs", np.array(tp.rs[rc, b])), ("pad", np.array(tp.pad[rc, b])), ("fresh", np.array(tp.fresh[rc, b])),
                    ("mu", np.array(tp.mu[rc, b])), ("gr", np.array(tp.gr[rc, b])), ("m", m), ("cut", cut), ("gd", np.array(tp.gd[rc, b])))
            if t - EFF <= tp.t - tp.ct:
                continue
            for key, v in item:
                out[key].append(v)
    return stack_replay(out) if len(out["m"]) >= max(2, B // 4) else None


def goal_decisions(tapes, rng, B, D, hold, lag=400, gamma=0.98):
    keys = ("x", "g", "h", "ef", "rs", "pad", "fresh", "mu", "gr", "m", "cut", "gd")
    out, tries = {k: [] for k in keys}, 0
    tapes = [tp for tp in tapes if tp.ct]
    w = gamma ** np.arange(hold)
    while tapes and len(out["m"]) < B and tries < 8:
        tries += 1
        tp = tapes[int(rng.integers(len(tapes)))]
        lo, hi = max(tp.t - tp.ct + 128, EFF + 1), tp.t - lag - hold * D
        if hi - lo < 64:
            continue
        bs, ts = rng.integers(tp.n, size=256 * B), rng.integers(lo, hi, size=256 * B)
        ga0 = tp.ga[ts % tp.c, bs]
        for i in np.flatnonzero((ga0 >= 0) & tp.fresh[ts % tp.c, bs])[:B - len(out["m"])]:
            b, t, gid = int(bs[i]), int(ts[i]), int(ga0[i])
            g = np.array(tp.gtok[gid % NG])
            if int(tp.gid[gid % NG]) != gid:
                continue
            every = np.arange(t, t + hold * D + 1) % tp.c
            on = np.cumprod((tp.ga[every, b] == gid) & tp.ok[every, b] & ~np.r_[False, tp.cut[every[:-1], b]]).astype(bool)
            if tp.mu.shape[-1] not in (STICK + 8, NA + 1) or not (tp.mu[every[on], b, -1] == (np.flatnonzero(on) % hold == 0)).all():
                continue
            rows = t + hold * np.arange(D + 1)
            rc = rows % tp.c
            m = np.cumprod(on[::hold] & tp.fresh[rc, b]).astype(bool)
            pay = (np.array(tp.gr[every[:-1], b]) * on[:-1]).reshape(D, hold) @ w
            ef = np.stack([(tp.pad[np.arange(q - EFF, q) % tp.c, b, 1:1 + NB] > 0).astype(np.float32).reshape(-1) for q in rows])
            item = (("x", np.array(tp.tok[rows % tp.ct, b])), ("g", g), ("h", np.array(tp.h[rc, b])), ("ef", ef), ("rs", np.array(tp.rs[rc, b])), ("pad", np.array(tp.pad[rc, b])), ("fresh", m.copy()),
                    ("mu", np.array(tp.mu[rc, b])), ("gr", np.r_[pay, 0.0].astype(np.float32)), ("m", m), ("cut", np.zeros(D + 1, bool)), ("gd", np.array(tp.gd[rc, b])))
            if t - EFF <= tp.t - tp.ct:
                continue
            for key, v in item:
                out[key].append(v)
    return stack_replay(out) if len(out["m"]) >= max(2, B // 4) else None


def goal_rl_loss(net, bt, gamma=0.98, lam=0.95, ent_w=1e-2, gain=1.0, steer=0.0, shrink=0.2, shape=0.0, adv_sd=0.0, pg_w=0.5, plan=0.0, donor=0.0):
    B, T1 = bt["m"].shape
    T = T1 - 1
    g = bt["g"][:, None].expand(-1, T1, -1, -1, -1).flatten(0, 1)
    z = net.goal.encode(bt["x"].flatten(0, 1), g, bt["h"].flatten(0, 1))
    res, val = net.goal.pad(z), net.goal.value(z).squeeze(-1)
    with torch.no_grad():
        base = net.act(bt["h"].flatten(0, 1).float(), bt["ef"].flatten(0, 1), bt["rs"].flatten(0, 1).float())
        plain = base
        if steer:
            base = base + steer * F.pad(net.goal.steer(z, plain), (0, NB + 1))
        if plan:
            base = base + plan * F.pad(net.flow.plan(bt["x"].flatten(0, 1), g, bt["h"].flatten(0, 1), plain).float(), (0, NB + 1))
        if donor and "gd" in bt:
            gd = bt["gd"].flatten(0, 1).long()
            has = (gd[:, 0] < STICK).float()[:, None]
            bits = (2.0 * (gd[:, 1:] > 0).float() - 1.0).masked_fill(gd[:, 1:] == 255, 0)
            bump = torch.cat([F.one_hot(gd[:, 0].clamp(max=STICK - 1), STICK).float(), bits, torch.zeros(len(gd), 1, device=gd.device)], -1)
            base = base + donor * has * bump
    lg, v = (base + gain * res.float()).view(B, T1, -1)[:, :T], 2.0 * torch.tanh(val.float()).view(B, T1)
    a, valid = bt["pad"][:, :T], bt["m"][:, :T]
    fresh, mu = bt["fresh"][:, :T], bt["mu"][:, :T].float()
    logged = mu.isfinite().all(-1) & (mu[..., :STICK].sum(-1) > 0)
    valid = valid & logged
    clock = (mu[..., NA] == 0) | (mu[..., NA] == 1) if mu.shape[-1] > NA else torch.zeros_like(fresh)
    draw, decision = (fresh & valid).float(), ((fresh | ~clock) & valid).float()
    p, b, s = policy(lg)
    lp = goal_action_logp(p, b, s, a, fresh, clock)
    lmu = goal_action_logp(mu[..., :STICK], mu[..., STICK:NA], switch_of(mu), a, fresh, clock)
    rho = torch.where(logged, (lp.detach() - lmu).clamp(max=20).exp(), 0.0)
    valid = valid.float()
    disc = gamma * (bt["m"][:, 1:] & ~bt["cut"][:, :T]).float()
    r = bt["gr"][:, :T].float() * valid
    if shape:
        with torch.no_grad():
            near = -(net.goal.time(z).float().softmax(-1) * torch.arange(NT, device=z.device)).sum(-1).view(B, T1) / (NT - 1)
            r = r + shape * (disc * near[:, 1:] - near[:, :T]) * valid
    vs, adv = vtrace(v.detach(), r, disc, rho * valid, lam)
    n, nd, choices = valid.sum().clamp(min=1.0), draw.sum().clamp(min=1.0), decision.sum().clamp(min=1.0)
    l_v = (((v[:, :T] - vs) ** 2) * valid).sum() / n
    rms = (((adv ** 2) * decision).sum() / choices).sqrt()
    sd = torch.as_tensor(adv_sd, device=adv.device).clamp(min=1e-3) if adv_sd else rms.clamp(min=1e-3)
    l_pg = -pg_w * (rho.clamp(max=1.0) * (adv / sd).clamp(-5.0, 5.0) * lp * decision).sum() / choices
    l_ent = ((p * p.log()).sum(-1) * draw).sum() / nd
    every = net.goal.held(z).float().view(B, T1, STICK)[:, :T]
    taken = every.gather(-1, a[..., :1].long()).squeeze(-1)
    l_h = (F.smooth_l1_loss(taken, adv / sd, reduction="none") * draw).sum() / nd + shrink * ((every ** 2).mean(-1) * valid).sum() / n
    with torch.no_grad():
        fit = 1.0 - (((taken - adv / sd) ** 2) * draw).sum() / (((adv / sd) ** 2) * draw).sum().clamp(min=1e-6)
    st = {"gr_v": float(l_v.detach()), "gr_pg": float(l_pg.detach()), "gr_rows": float(valid.sum()), "gr_draws": float(draw.sum()), "gr_pay": float(r.sum() / B), "gr_vmean": float((v[:, :T].detach() * valid).sum() / n),
          "gr_rho": float((rho * decision).sum() / choices), "gr_adv": float(rms), "held_fit": float(fit), "held_spread": float((every.detach().std(-1) * valid).sum() / n)}
    return l_v + l_pg + ent_w * l_ent + l_h, st


def flow_pairs(tapes, rng, B, hold):
    out = {k: [] for k in ("x", "y", "h", "pad")}
    tapes = [tp for tp in tapes if tp.ct]
    tries = 0
    while tapes and len(out["h"]) < B and tries < 6:
        tries += 1
        tp = tapes[int(rng.integers(len(tapes)))]
        lo, hi = max(tp.t - tp.ct + 128, 1), tp.t - 64 - hold
        if hi - lo < 64:
            continue
        bs, ts = rng.integers(tp.n, size=8 * B), rng.integers(lo, hi, size=8 * B)
        span = (ts[:, None] + np.arange(hold + 1)[None]) % tp.c
        pads = tp.pad[span, bs[:, None]]
        good = (pads[:, :hold] == pads[:, :1]).all((1, 2)) & tp.lit[span, bs[:, None]].all(1) & tp.ok[span, bs[:, None]].all(1) & (tp.lid[span, bs[:, None]] == tp.lid[span[:, :1], bs[:, None]]).all(1) & ~tp.cut[span[:, :-1], bs[:, None]].any(1)
        for i in np.flatnonzero(good)[:B - len(out["h"])]:
            b, t = int(bs[i]), int(ts[i])
            item = (np.array(tp.tok[t % tp.ct, b]), np.array(tp.tok[(t + hold) % tp.ct, b]), np.array(tp.h[t % tp.c, b]), np.array(tp.pad[t % tp.c, b]))
            if t <= tp.t - tp.ct:
                continue
            for key, v in zip(("x", "y", "h", "pad"), item):
                out[key].append(v)
    return stack_replay(out) if len(out["h"]) >= B // 4 else None


def flow_loss(net, bt):
    x, y, h, pad = bt["x"], bt["y"], bt["h"], bt["pad"]
    seen, w = field(x, y, net.flow.where)
    z = net.flow.scene(x, h).float()
    out = net.flow(z, pad[:, 0].long(), ((pad[:, 1:] > 0) & (pad[:, 1:] != 255)).float())
    loss = (F.smooth_l1_loss(out.float(), seen, reduction="none", beta=0.05).sum(-1) * w).sum() / w.sum().clamp(min=1.0)
    with torch.no_grad():
        fit = 1.0 - (((out.float() - seen) ** 2).sum(-1) * w).sum() / ((seen ** 2).sum(-1) * w).sum().clamp(min=1e-6)
        err = (((net.flow.every(z[:32], torch.zeros(len(z[:32]), NB, device=x.device)) - seen[:32, None]) ** 2).sum(-1) * w[:32, None]).sum(-1) / w[:32].sum(-1, keepdim=True).clamp(min=1e-3)
        net.flow.spread.mul_(0.99).add_(0.01 * err.std(-1).mean())
    return loss, {"flow_loss": float(loss.detach()), "flow_fit": float(fit), "flow_rows": float(len(x)), "flow_spread": float(net.flow.spread)}
