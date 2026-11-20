import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.goals import Goals, TASK_WIDTH
from couch.agent.hud import OBJECTIVE_HOLD, OBJECTIVE_STABLE

GRID, K = (15, 20), 64
STICK, NB = 25, 9
NA = STICK + NB
NSC = 8
OBJECTIVE_SC = 5
EFF = 8
BINS = 255
ZD = 64
NMEM = 256
STILL = 12
SIZES = {"S": dict(d=384, layers=6, heads=6), "M": dict(d=768, layers=12, heads=12), "L": dict(d=1024, layers=16, heads=16)}
TRUNK = ("enc.", "inp_a", "inp_s", "inp_f", "blocks.", "norm.", "mem.", "mem_out.")
POLICY = ("pi.", "eff.", "fast_", "rs_pi.", "sw.", "goals.")
HEADS = POLICY + ("v.", "rs_v.", "reach.", "wm.", "nv.", "nov.")
BRAIN = ("inp_a", "inp_s", "inp_f", "blocks.", "norm.", "mem.", "mem_out.")
EYES = ("enc.",)
SW0 = -1.126
NRS = 3


def tok(x):
    return (x.float() / 32.0).clamp(-4.0, 4.0)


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


class Novelty(nn.Module):
    def __init__(self, d, k=128):
        super().__init__()
        g = torch.Generator().manual_seed(1)
        self.register_buffer("w1", torch.randn(d, 512, generator=g) / d ** 0.5)
        self.register_buffer("w2", torch.randn(512, k, generator=g) / 512 ** 0.5)
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))
        self.pred = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, k))

    def forward(self, e):
        x = ((e.float() - self.mu) / self.sd).clamp(-5.0, 5.0)
        with torch.autocast(x.device.type, enabled=False):
            return (self.pred(x) - F.gelu(x @ self.w1) @ self.w2).square().mean(-1)


class Net(nn.Module):
    def __init__(self, size="S", ctx=256, goals=False, long_goals=False, objective_prices=None):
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
        self.wm = nn.Sequential(nn.Linear(4 * d + NA, 512), nn.GELU(), nn.Linear(512, d))
        self.nov, self.nv = Novelty(d), nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, BINS))
        nn.init.zeros_(self.sw.weight)
        nn.init.constant_(self.sw.bias, SW0)
        for m in (self.mem_out, self.eff, self.v[-1], self.rs_pi, self.rs_v, self.wm[-1], self.nv[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.goals = None
        self.objective_prices, self.objective_first = None, False
        if objective_prices is not None:
            self.set_objective_prices(objective_prices)
        if goals:
            self.enable_goals()
            if long_goals:
                self.extend_goals()

    def enable_goals(self):
        if self.goals is None:
            self.goals = Goals(self.d, NA + 1).to(self.inp_a.weight.device)
        self.cfg["goals"] = True

    def extend_goals(self):
        self.goals.extend()
        self.cfg["long_goals"] = True

    def enable_skills(self):
        self.enable_goals()
        self.extend_goals()
        self.goals.enable_skills(self.d, NA + 1)
        if self.objective_prices is not None:
            self.goals.skill_value.prices.copy_(self.goals.skill_value.prices.new_tensor(self.objective_prices))
        self.cfg["skills"] = True

    def enable_planning(self):
        from couch.agent.dynamics import Dynamics
        self.enable_skills()
        if self.goals.dynamics is None:
            self.goals.dynamics = Dynamics(self.d, self.goals.skill_value.hypotheses).to(self.inp_a.weight.device)
        self.goals.dynamics.objective_price.copy_(self.goals.skill_value.prices[0])
        self.cfg["planning"] = True

    def enable_aim(self):
        self.enable_skills()
        self.goals.enable_aim(self.d)
        self.cfg["aim"] = True

    def load_aim(self, path):
        self.enable_aim()
        weights = torch.load(path, weights_only=True, map_location=self.inp_a.weight.device)
        keys = {key for key in self.goals.state_dict() if key in ("overlay", "patch_prior") or key.startswith(("aim.", "avatar.", "landmarks."))}
        if set(weights) != keys:
            raise ValueError("visual reaching needs the matching worker, locator, overlay and target chooser")
        self.goals.load_state_dict(weights, strict=False)

    def enable_revision(self):
        from couch.agent.revision import Revision
        if not self.cfg.get("aim"):
            raise ValueError("movement revision requires a visually directed controller")
        if self.goals.revision is None:
            self.goals.revision = Revision(self.d).to(self.inp_a.weight.device)
        self.cfg["revision"] = True

    def enable_detour(self):
        self.enable_revision()
        self.goals.revision.enable_detour()
        self.cfg["detour"] = True

    def enable_cue(self):
        from couch.agent.cue import Cue
        self.enable_goals()
        if self.goals.cue is None:
            self.goals.cue = Cue(self.d).to(self.inp_a.weight.device)
            self.goals.task_in = nn.Linear(TASK_WIDTH, self.d, bias=False).to(self.inp_a.weight.device)
            nn.init.zeros_(self.goals.task_in.weight)
        self.cfg["cue"] = True

    def enable_access(self):
        if not self.cfg.get("cue"):
            raise ValueError("learning native choice transitions requires the task reader")
        self.goals.cue.enable_access()
        self.cfg["access"] = True

    def with_task(self, h, task):
        if not self.cfg.get("cue") or task is None:
            return h
        return h + self.goals.task_in(task.float()).to(h.dtype)

    def enable_patch_query(self):
        from couch.agent.patch_query import PatchQuery
        if not self.cfg.get("cue") or not self.cfg.get("aim"):
            raise ValueError("a task-conditioned patch query needs visual goals and a task reader")
        if self.goals.patch_query is None:
            self.goals.patch_query = PatchQuery(self.d).to(self.inp_a.weight.device)
        self.cfg["patch_query"] = True

    def enable_affordance(self):
        from couch.agent.affordance import Affordance
        if not self.cfg.get("aim"):
            raise ValueError("patch attainability requires visual reaching")
        if self.goals.affordance is None:
            self.goals.affordance = Affordance(self.d).to(self.inp_a.weight.device)
        self.cfg["affordance"] = True

    def set_objective_prices(self, prices):
        objective, progress = map(float, prices)
        if not np.isfinite([objective, progress]).all() or not 0 <= progress < objective:
            raise ValueError("the objective price must exceed the nonnegative progress price")
        self.objective_first, self.objective_prices = True, (objective, progress)
        self.cfg["objective_prices"] = list(self.objective_prices)
        if self.goals is not None and self.goals.skill_value is not None:
            self.goals.skill_value.prices.copy_(self.goals.skill_value.prices.new_tensor(self.objective_prices))
        bins = np.linspace(-20.0, 20.0, BINS)
        self.event_splits = [int(np.clip(bins.searchsorted(np.log1p(price / 2), side="right"), 1, BINS - 1)) for price in self.objective_prices]

    def event_logits(self, lg):
        lg = lg.float()
        return torch.stack([lg[..., j, k:].logsumexp(-1) - lg[..., j, :k].logsumexp(-1) for j, k in enumerate(self.event_splits)], -1)

    def event_values(self, lg):
        logits = self.event_logits(lg)
        return logits.sigmoid() * logits.new_tensor(self.objective_prices)

    def encode(self, x):
        B, T = x.shape[:2]
        return self.enc(tok(x.reshape(B * T, *GRID, K)).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)).view(B, T, -1)

    def embed(self, x, a, sc, f, e=None):
        e = self.encode(x) if e is None else e
        return e + self.inp_a(pad32(a)) + self.inp_s(sc.float()) + f.float().unsqueeze(-1) * self.inp_f

    def bias(self, T, dev, dtype):
        i = torch.arange(T, device=dev)
        dist = (i[:, None] - i[None, :]).float()
        b = -self.slopes[:, None, None] * dist
        return b.masked_fill((dist < 0) | (dist >= self.ctx), float("-inf")).to(dtype)

    def forward(self, x, a, sc, f, e=None):
        z = self.embed(x, a, sc, f, e)
        bias = self.bias(z.shape[1], z.device, z.dtype)
        for blk in self.blocks:
            z = blk(z, bias)
        return self.norm(z)

    def act(self, h, e, rs=None):
        if e.shape[-1] == EFF * 7:
            e = F.pad(e.unflatten(-1, (EFF, 7)), (0, NB - 7)).flatten(-2)
        x = self.pi[0](h) + self.eff(e.to(h.dtype))
        if rs is not None:
            x = x + self.rs_pi(rs_feat(rs).to(x.dtype))
        y = self.pi[1](x)
        pad = self.pi[2](y).float() + 4.0 * torch.tanh((h.float() @ self.fast_w.T + self.fast_b) / 4.0)
        out = torch.cat([pad, self.sw(y).float()], -1)
        return out

    def critic(self, h, th, rs=None):
        if rs is not None:
            h = h + self.rs_v(rs_feat(rs).to(h.dtype))
        lg = self.v(h).view(*h.shape[:-1], 2, BINS)
        return lg, self.event_values(lg).sum(-1) if self.objective_first else th.mean(lg).mean(-1)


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
    if name == "inp_a.weight":
        out = F.pad(old, (0, added))
    elif name == "wm.0.weight" and shape[1] == 4 * (old.shape[1] - NA) + NA:
        out = F.pad(old, (0, shape[1] - old.shape[1]))
    elif name == "eff.weight":
        out = F.pad(old.unflatten(-1, (EFF, 7)), (0, added)).flatten(-2)
    elif name in ("pi.2.weight", "pi.2.bias", "fast_w", "fast_b"):
        fill = -2.75 if weight and name == "pi.2.bias" else 0.0
        out = torch.cat([old, old.new_full((added, *old.shape[1:]), fill)])
    else:
        return old
    if out.shape != shape:
        raise ValueError(f"incompatible {name} shape {old.shape} for {shape}")
    return out


def load_adam(opt, saved, net):
    names = {id(p): n for n, p in net.named_parameters()}
    old_groups = saved["param_groups"]
    if all("param_names" in g for g in old_groups):
        current = opt.state_dict()
        for old, group, actual in zip(old_groups, current["param_groups"], opt.param_groups):
            group["param_names"] = [names[id(p)] for p in actual["params"]]
            ids = dict(zip(group["param_names"], group["params"], strict=True))
            for name, index in zip(old["param_names"], old["params"], strict=True):
                if name in ids and index in saved["state"]:
                    current["state"][ids[name]] = saved["state"][index]
            group.update({k: v for k, v in old.items() if k not in ("params", "param_names")})
        saved = current
    elif len(old_groups) != len(opt.param_groups) or len(old_groups[0]["params"]) != len(opt.param_groups[0]["params"]):
        current = opt.state_dict()
        for i, group in enumerate(old_groups):
            ids = current["param_groups"][i]["params"]
            if i == 0 and len(group["params"]) != len(ids):
                pairs = list(zip(ids, opt.param_groups[i]["params"], strict=True))
                inherited = pairs
                for prefix in (("goals.cue.access.",), ("goals.revision.detour_score.",), ("goals.patch_query.", "goals.affordance."), ("goals.cue.", "goals.task_in."), ("goals.revision.",), ("goals.aim.", "goals.avatar.", "goals.landmarks."), ("goals.dynamics.",), ("goals.skills.", "goals.skill_value."), ("goals.far",), ("goals.",)):
                    inherited = [(j, p) for j, p in inherited if not names[id(p)].startswith(prefix)]
                    ids = [j for j, p in inherited]
                    if len(group["params"]) == len(ids):
                        break
            if i == 1 and len(group["params"]) != len(ids):
                ids = [j for j, p in zip(ids, opt.param_groups[i]["params"], strict=True) if not names[id(p)].startswith("wm.")]
            for old, new in zip(group["params"], ids, strict=True):
                if old in saved["state"]:
                    current["state"][new] = saved["state"][old]
            current["param_groups"][i].update({k: v for k, v in group.items() if k != "params"})
        saved = current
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
    cfg = s["cfg"]
    net = Net(cfg["size"], cfg["ctx"], cfg.get("goals", False), cfg.get("long_goals", False), cfg.get("objective_prices")).to(dev)
    if cfg.get("skills"):
        net.enable_skills()
    if cfg.get("planning"):
        net.enable_planning()
    if cfg.get("aim"):
        net.enable_aim()
    if cfg.get("revision"):
        net.enable_revision()
    if cfg.get("detour"):
        net.enable_detour()
    if cfg.get("cue"):
        net.enable_cue()
    if cfg.get("access"):
        net.enable_access()
    if cfg.get("patch_query"):
        net.enable_patch_query()
        if cfg.get("best_proposal"):
            net.cfg["best_proposal"] = net.goals.best_proposal = True
    if cfg.get("affordance"):
        net.enable_affordance()
    own = net.state_dict()
    keep = {k: expand_buttons(k, v, own[k].shape, weight=True) for k, v in s["net"].items() if k in own}
    keep = {k: v for k, v in keep.items() if own[k].shape == v.shape}
    net.load_state_dict(keep, strict=False)
    missing = [k for k in own if k not in keep]
    if any(k.startswith(TRUNK + ("pi.", "fast_", "goals.")) for k in missing):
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


def brain(net, bt, native_left=None):
    start = 1 if native_left is None else native_left
    pads = bt["pad"][:, :-1]
    if native_left is not None:
        initial = torch.zeros_like(bt["pad"][:, :1])
        initial[..., 0] = STILL
        pads = torch.cat((initial, pads[:, start:]), 1)
    y = net(None, pads, bt["sc"][:, start:], bt["first"][:, start:], bt["e"][:, start:].float())
    initial_m = bt["m"][:, start:start + 1].float()
    with torch.autocast(y.device.type, enabled=False):
        out, _ = net.mem(y.float(), initial_m[:, 0][None].contiguous())
    m = torch.cat([initial_m, out[:, :-1]], 1)
    h = y + net.mem_out(m.to(y.dtype)).to(y.dtype)
    return torch.cat([bt["h"][:, :start].to(h.dtype), h], 1)


def wm_feat(e):
    return F.layer_norm(e.float(), e.shape[-1:])


def wm_input(h, pad, e, prev, older):
    return torch.cat((h.float(), pad32(pad), e, e - prev, prev - older), -1)


def wm_loss(net, h, bt, P):
    e = wm_feat(bt["e"][:, P - 2:])
    x = wm_input(h[:, P:-1], bt["pad"][:, P:-1], e[:, 2:-1], e[:, 1:-2], e[:, :-3])
    err = (net.wm(x) - (e[:, 3:] - e[:, 2:-1])).square().mean(-1)
    lit, lid = bt["lit"][:, P - 2:], bt["lid"][:, P - 2:]
    keep = lit.unfold(1, 4, 1).all(-1) & (lid.unfold(1, 4, 1) == lid[:, 3:, None]).all(-1) & bt["ok"][:, P:-1]
    loss = (err * keep).sum() / keep.sum().clamp(min=1)
    return loss, {"wm_loss": float(loss.detach()), "wm_rows": float(keep.sum())}


@torch.no_grad()
def step(net, cache, x, a, sc, f):
    e = net.encode(x[:, None])
    z = net.embed(None, a[:, None], sc[:, None], f[:, None], e)
    slot = cache.t % net.ctx
    cache.tick[slot] = cache.t
    bias = cache.bias(net, z.dtype)
    for l, blk in enumerate(net.blocks):
        z = blk(z, bias, (cache.k[l], cache.v[l], slot))
    cache.t += 1
    return net.norm(z)[:, 0], e[:, 0]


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
        "lit": ((), np.bool_), "cut": ((), np.bool_), "ok": ((), np.bool_), "won": ((), np.int32), "rs": ((2,), np.float16), "e": None, "m": ((NMEM,), np.float16), "sc": ((NSC,), np.float16), "first": ((), np.bool_),
        "intent": ((), np.uint8), "age": ((), np.uint8), "intent_lp": ((), np.float16), "task": ((TASK_WIDTH,), np.float16), "comparison": ((K + 1,), np.float16)}
SCREEN_FIELDS = ("token_health", "rgb_health", "resource_visible", "first", "progress_gained", "health_lost")
INTRINSIC = {"reach", "surprise", "visual_surprise_v2"}


class Tape:
    def __init__(self, path, n=0, d=0, cap=0, create=False, meta=None):
        self.path = path
        self.native_prices = None
        self.reviewed_awards = {}
        self.outcome_cache = {}
        self.long_outcomes = False
        self.marked = create or os.path.isfile(os.path.join(path, "won.npy"))
        if create:
            self.n, self.d, self.c, self.meta = n, d, cap, dict(meta or {})
            self.meta["id"] = os.urandom(16).hex()
            self.meta["objective_counts"] = True
            os.makedirs(path, exist_ok=True)
        else:
            m = json.load(open(os.path.join(path, "meta.json")))
            self.n, self.d, self.c, self.meta = m["n"], m["d"], m["cap"], m.get("meta", {})
        self.screen = None
        trace = os.path.join(path, "goal_trace.npy")
        self.goal_trace = None
        if create and (self.meta.get("goals") or self.meta.get("fixed_weights") is False):
            self.goal_trace = np.lib.format.open_memmap(trace, mode="w+", dtype=np.float16, shape=(self.c, self.n, Goals.width + 1))
        elif not create and os.path.isfile(trace):
            self.goal_trace = np.lib.format.open_memmap(trace, mode="r")
        if self.meta.get("screen_fields"):
            fields = tuple(self.meta["screen_fields"])
            if fields not in (SCREEN_FIELDS, SCREEN_FIELDS + ("pain_level",)):
                raise ValueError("unsupported screen observation fields")
            self.screen = np.lib.format.open_memmap(os.path.join(path, "screen.npy"), mode="w+" if create else "r",
                                                    dtype=np.int16, shape=(self.c, self.n, len(fields)) if create else None)
        for k, spec in TAPE.items():
            shape, dt = ((self.d,), np.float16) if spec is None else spec
            f = os.path.join(path, k + ".npy")
            if not create and not os.path.exists(f):
                if (self.meta.get("brain") and k in ("e", "m", "sc", "first") or self.meta.get("goals") and k in ("intent", "age", "intent_lp")
                        or self.meta.get("cue") and k == "task" or self.meta.get("patch_query") and k == "comparison"):
                    raise FileNotFoundError(f)
                setattr(self, k, np.broadcast_to(np.array(np.nan if k == "mu" else 0, dtype=dt), (self.c, self.n) + shape))
                continue
            setattr(self, k, np.lib.format.open_memmap(f, mode="w+" if create else "r", dtype=dt, shape=(self.c, self.n) + shape if create else None))
        self.head = np.lib.format.open_memmap(os.path.join(path, "head.npy"), mode="w+" if create else "r", dtype=np.int64, shape=(1 + n,) if create else None)
        if create:
            self.ok[:] = False
            self.write_meta()

    def write_meta(self):
        tmp = os.path.join(self.path, "meta.tmp")
        with open(tmp, "w") as f:
            json.dump({"n": self.n, "d": self.d, "cap": self.c, "meta": self.meta}, f)
        os.replace(tmp, os.path.join(self.path, "meta.json"))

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

    def replay_burn(self, trunks, eyes):
        if self.meta.get("eyes", eyes) != eyes:
            raise ValueError(f"{self.path}: different frozen eyes")
        if trunks == {self.meta.get("trunk")} and (self.meta.get("fixed_weights") or not self.meta.get("brain")):
            return 0
        if not self.meta.get("brain") or self.meta.get("eyes") != eyes:
            raise ValueError(f"{self.path}: replay across learned brains needs recorded brain inputs from the same eyes")
        return 512

    def use_reward(self, reward, events=False):
        source = self.meta.get("reward")
        self.native_prices = None
        if source == reward and not events:
            return True
        if not source or any(reward.get(k) for k in INTRINSIC) or self.screen is None or not self.marked or not isinstance(self.cut, np.memmap):
            return False
        if any(source.get(k) != reward.get(k) for k in (source.keys() | reward.keys()) - INTRINSIC - {"coin", "star", "pain", "death"}):
            return False
        self.native_prices = tuple(reward[k] for k in ("coin", "star", "pain", "death"))
        return True

    def new_record(self, tick, body, count):
        key = (body, tick, count)
        if key in self.reviewed_awards:
            return self.reviewed_awards[key]
        oldest = max(0, self.t - self.c + 1)
        if tick < oldest or tick + OBJECTIVE_HOLD >= self.t:
            return True
        if oldest:
            self.reviewed_awards = {k: v for k, v in self.reviewed_awards.items() if k[1] >= oldest}
        rows = np.arange(oldest, tick + 1) % self.c
        resets = np.flatnonzero(self.first[rows, body])
        if len(resets):
            rows = rows[resets[-1]:]
        level = self.sc[(tick + OBJECTIVE_HOLD) % self.c, body, OBJECTIVE_SC]
        past = self.sc[rows, body, OBJECTIVE_SC]
        repeated = np.any(self.won[rows[:-1], body] >= count)
        if len(past) > 1 and level > past[-1]:
            cuts = np.flatnonzero(np.r_[True, past[1:-1] != past[:-2], True])
            durable = np.diff(cuts) >= OBJECTIVE_STABLE
            repeated |= np.any(past[cuts[:-1][durable]] >= level)
        self.reviewed_awards[key] = not repeated
        return not repeated

    def objective_marks(self, rows, body):
        marks = self.won[rows, body]
        if self.meta.get("record_high_objectives") or not self.meta.get("brain") or not self.meta.get("objective_counts") or not np.any(marks > 0):
            return marks
        indices = np.broadcast_to(np.arange(self.c)[:, None], self.won.shape)[rows, body]
        bodies = np.broadcast_to(np.arange(self.n), self.won.shape)[rows, body]
        out = np.array(marks, copy=True)
        last = self.t - 1
        for j in np.flatnonzero(out > 0):
            tick = last - (last - int(indices.flat[j])) % self.c
            if not self.new_record(tick, int(bodies.flat[j]), int(out.flat[j])):
                out.flat[j] = 0
        return out

    def count_progress(self, clock):
        if self.screen is None:
            return
        lo, hi = max(1, self.t - self.c + 2), self.ready(0)
        seen = clock["seen"].setdefault(self.key, np.full(self.n, lo, dtype=np.int64))
        for body in np.flatnonzero(hi > np.maximum(seen, lo)):
            rows = np.arange(max(seen[body], lo), hi[body]) % self.c
            prev = (rows - 1) % self.c
            eligible = self.ok[prev, body] & ~self.cut[prev, body] & ~self.first[rows, body] & (self.lid[prev, body] == self.lid[rows, body])
            clock["decisions"] += int(eligible.sum())
            clock["events"] += int((eligible & (self.screen[rows, body, 4] > 0)).sum())
        np.maximum(seen, hi, out=seen)

    def outcomes(self, ticks, body, delay=False):
        labels = np.full(len(ticks), np.nan, np.float32)
        if not self.marked or delay and self.screen is None or len(self.head) == 1 and not self.meta.get("closed"):
            return labels
        lo, hi = max(0, self.t - self.c + 1), int(self.ready(0)[body])
        key, unknown = (body, delay), -2 if delay else -1
        if key not in self.outcome_cache:
            self.outcome_cache[key] = np.full(self.c, unknown, np.int32 if delay else np.int8), lo, lo
        ring, seen, pending = self.outcome_cache[key]
        seen, pending = max(lo, seen), max(lo, pending)
        if hi > seen:
            rows = np.arange(seen, hi) % self.c
            ring[rows] = unknown
            won, cut, ok = self.objective_marks(rows, body) != 0, self.cut[rows, body], self.ok[rows, body]
            arrived = self.screen[rows, body, 4] > 0 if delay else won
            if delay and self.meta.get("cue"):
                arrived |= (self.task[rows, body, -1] > .5) & (self.task[(rows - 1) % self.c, body, -1] <= .5)
            boundary = self.first[rows, body] | (self.lid[rows, body] != self.lid[(rows - 1) % self.c, body])
            for j in np.flatnonzero(boundary | ~ok | cut | won | arrived):
                tick = seen + j
                if not boundary[j] and (won[j] or cut[j] or arrived[j]):
                    start = np.arange(pending, tick)
                    value = int(won[j])
                    if delay:
                        value = tick - start - 1 if arrived[j] else -1
                    ring[start % self.c] = value
                pending = tick + int(cut[j] or not ok[j])
            self.outcome_cache[key] = ring, hi, pending
        held = (ticks >= max(lo, self.t - self.c + 1)) & (ticks < hi)
        value = ring[ticks[held] % self.c]
        labels[held] = np.where(value != unknown, value, np.nan)
        return labels

    def read(self, key, rows, body):
        if key == "won":
            return self.objective_marks(rows, body)
        if key == "rew" and self.native_prices is not None:
            coin, star, pain, death = self.native_prices
            events = self.screen[rows, body, 4:6].astype(np.float32)
            return (coin * events[..., 0] + star * (self.objective_marks(rows, body) != 0) - pain * events[..., 1] - death * self.cut[rows, body]).astype(np.float32)
        if key == "rew" and self.marked and not self.meta.get("record_high_objectives") and np.any(self.won[rows, body] > 0):
            rejected = (self.won[rows, body] > 0) & (self.objective_marks(rows, body) == 0)
            return self.rew[rows, body] - np.float32((self.meta.get("reward") or {}).get("star", 0)) * rejected
        return getattr(self, key)[rows, body]

    def live(self, t):
        return max(0, self.t - self.c + 1) <= t <= self.t

    def open(self, t):
        k = t % self.c
        self.rew[k], self.cut[k], self.ok[k] = 0.0, False, True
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
        return self.objective_marks(k, i) != 0 if self.marked else (pay > 0) & (self.rew[k, i] >= pay * 0.5)

    def end(self, a, t, i):
        if not self.live(a):
            return False
        self.cut[a % self.c, i] = True
        if t > a:
            rows = np.arange(a + 1, t) % self.c
            self.ok[rows[self.lid[rows, i] == self.lid[a % self.c, i]], i] = False
        return True

    def fill(self, t, h, pad, mu, fresh, lit, lid, received, rs, settled=None, readings=None, pain_level=None, e=None, m=None, sc=None, first=None, intent=0, age=0, intent_lp=0, goal_trace=None, task=None, comparison=None):
        k = t % self.c
        if goal_trace is not None:
            self.goal_trace[k] = goal_trace
        if task is not None:
            self.task[k] = task
        if comparison is not None:
            self.comparison[k] = comparison
        self.ok[k] &= received
        self.h[k], self.pad[k], self.mu[k], self.fresh[k], self.lit[k], self.lid[k], self.rs[k] = h, pad, mu, fresh, lit, lid, rs
        self.intent[k], self.age[k], self.intent_lp[k] = intent, age, intent_lp
        if e is not None:
            self.e[k], self.m[k], self.sc[k], self.first[k] = e, m, sc, first
        if self.screen is not None and readings is not None:
            self.screen[k, :, :4] = readings
            if pain_level is not None:
                self.screen[k, :, 6] = pain_level
        self.head[1:] = t + 1 if settled is None else settled
        self.head[0] = t + 1


def replay_row(key, x):
    if key == "pad" and x.shape[-1] == 8:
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
    batch = []
    for j in rng.choice(len(tapes), size=B, p=w / w.sum()):
        tp, (lo, hi, width) = tapes[j], spans[j]
        if (hi == hi[0]).all():
            s, b = int(rng.integers(lo, hi[0])), int(rng.integers(tp.n))
        else:
            b = int(rng.choice(tp.n, p=width / width.sum()))
            s = int(rng.integers(lo, hi[b]))
        batch.append((tp, b, s))
    return read_windows(batch, T, P)


def read_windows(batch, T, P):
    out, traces = {k: [] for k in TAPE}, []
    long_outcomes = any(tp.long_outcomes for tp, _, _ in batch)
    for tp, b, s in batch:
        ticks = np.arange(s - P, s + T + 1)
        rows = ticks.clip(min=0) % tp.c
        out.setdefault("win_before_end", []).append(tp.outcomes(ticks, b))
        if long_outcomes:
            out.setdefault("progress_delay", []).append(tp.outcomes(ticks, b, delay=True))
        for k in TAPE:
            values = tp.read(k, rows, b)
            if s < P:
                values[:P - s] = {"cut": True, "lid": -1, "mu": np.nan}.get(k, 0)
                if k == "pad":
                    values[:P - s, 0] = STILL
            out[k].append(values)
        traces.append(tp.goal_trace[rows, b] if tp.goal_trace is not None and out["intent"][-1].any() else None)
        if s < P and traces[-1] is not None:
            traces[-1][:P - s] = np.nan
    if any(trace is not None for trace in traces):
        out["goal_trace"] = [trace if trace is not None else np.full((P + T + 1, Goals.width + 1), np.nan, np.float16) for trace in traces]
    return stack_replay(out)


def first_windows(tapes, cursors, rng, B, T, P, lag, flush):
    groups = {}
    for tp in tapes:
        oldest = max(0, tp.t - tp.c + 1)
        cursor = cursors.setdefault(tp.key, np.zeros(tp.n, np.int64))
        native = (oldest == 0) & tp.first[0]
        starts = np.maximum(cursor, np.where(native, 0, oldest + P))
        available = tp.ready(0 if len(tp.head) > 1 else lag) - 1 - starts
        for b in np.flatnonzero(available >= (1 if flush or tp.meta.get("closed") else T)):
            s = int(starts[b])
            burn = max(EFF, min(P, s)) if native[b] else P
            left = max(0, burn - s) if native[b] and s <= P else None
            width = min(T, int(available[b]))
            groups.setdefault((burn, left, width), []).append((tp, b, s))
    if not groups:
        return None
    keys = list(groups)
    sizes = np.array([len(groups[k]) * k[2] for k in keys], np.float64)
    key = keys[rng.choice(len(keys), p=sizes / sizes.sum())]
    burn, left, width = key
    group = groups[key]
    batch = [group[i] for i in rng.choice(len(group), size=min(B, len(group)), replace=False)]
    data = read_windows(batch, width, burn)
    if any(max(0, tp.t - tp.c + 1) > max(0, s - burn) for tp, _, s in batch):
        return None
    return data, burn, left, [(tp.key, b, s, s + width) for tp, b, s in batch]


def event_flags(rew, won, prices):
    objective = won != 0
    progress = (prices[1] > 0) & (rew > objective * prices[0] + .5 * prices[1])
    return objective, progress


def returns(rew, cut, lid, gamma, ok=None, won=None, prices=None, closed=True):
    if prices is not None:
        if won is None:
            raise ValueError("next-event returns need confirmed objective markers")
        objective, progress = event_flags(rew, won, prices)
        R = np.full((len(rew), 2), np.nan, np.float32)
        if len(R) and (closed or cut[-1]):
            R[-1] = 0.
        for t in range(len(R) - 2, -1, -1):
            if cut[t] or lid[t] != lid[t + 1]:
                R[t] = 0.
            elif ok is None or ok[t]:
                R[t, 0] = prices[0] if objective[t + 1] else R[t + 1, 0]
                next_progress = 0. if objective[t + 1] or gamma == 0 else gamma * R[t + 1, 1]
                R[t, 1] = prices[1] if progress[t + 1] else next_progress
        return R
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
            target = returns(tp.read("rew", rows, b), cut, lid, gamma, ok)[pick]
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
    def __init__(self, k=32, longest=4000, prices=None, directory=None):
        self.k, self.longest, self.prices, self.lives = k, longest, prices, []
        self.temp = tempfile.TemporaryDirectory() if directory is None else None
        self.directory = Path(self.temp.name if directory is None else directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect("")
        self.db.execute("CREATE TABLE awards(event TEXT UNIQUE, signature TEXT, file TEXT, length INTEGER, traced INTEGER, score REAL, count INTEGER, sample INTEGER UNIQUE)")
        self.db.execute("CREATE INDEX award_signature ON awards(signature)")
        self.available, self.traced = 0, False

    def __len__(self):
        return len(self.lives) + self.db.execute("SELECT count(*) FROM awards").fetchone()[0]

    def top(self, n):
        scores = [v for v, _ in self.lives[:n]] + [row[0] for row in self.db.execute("SELECT score FROM awards ORDER BY score DESC LIMIT ?", (n,))]
        return sorted(scores, reverse=True)[:n]

    def _insert(self, record):
        length, traced = record[3:5]
        sample = self.available + 1 if length >= 2 else None
        self.db.execute("INSERT INTO awards VALUES (?,?,?,?,?,?,?,?)", (*record, sample))
        self.available += int(sample is not None)
        self.traced |= bool(traced and sample is not None)

    @staticmethod
    def _open(directory, record):
        event, _, name, _, _, _, count = record[:7]
        tensors = torch.load(directory / name, map_location="cpu", weights_only=True, mmap=True)
        life = {k: v.numpy() for k, v in tensors.items()}
        receipt = json.loads(event) if event is not None else None
        life["event"] = tuple(receipt) if isinstance(receipt, list) else receipt
        if count:
            life["objective_count"] = count
        return life

    def restore(self, path, compatible=True):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(saved, (list, tuple)):
            yield from saved
            return
        archive = (Path(path).parent / saved["award_index"]).resolve()
        source = sqlite3.connect(archive.as_uri() + "?mode=ro", uri=True)
        try:
            for record in source.execute("SELECT event,signature,file,length,traced,score,count FROM awards ORDER BY rowid"):
                if not compatible:
                    yield record[5], self._open(archive.parent, record)
                    continue
                origin, dest = archive.parent / record[2], self.directory / record[2]
                if not origin.is_file():
                    raise FileNotFoundError(origin)
                if not dest.exists():
                    try:
                        os.link(origin, dest)
                    except OSError:
                        temp = dest.with_suffix(".tmp-" + os.urandom(8).hex())
                        shutil.copyfile(origin, temp)
                        os.replace(temp, dest)
                self._insert(record)
        finally:
            source.close()
        yield from saved["ordinary"]

    def save(self, path):
        path = Path(path)
        index = self.directory / ("index-" + os.urandom(12).hex() + ".sqlite")
        self.db.commit()
        snapshot = sqlite3.connect(index)
        try:
            self.db.backup(snapshot)
        finally:
            snapshot.close()
        reference = os.path.relpath(index, path.parent)
        publish({"ordinary": self.lives, "award_index": reference}, path)
        return reference

    def offer(self, score, life, peak=0):
        award = "event" in life
        if not award and self.k <= 0:
            return False
        length = len(life["h"])
        size = length if award and self.prices is not None else self.longest
        start = max(0, min(peak - size // 2, length - size))
        rows = slice(start, start + size)
        h, pad = life["h"][rows], life["pad"][rows]
        if award:
            event = None if life["event"] is None else json.dumps(life["event"], separators=(",", ":"))
            if event is not None and self.db.execute("SELECT 1 FROM awards WHERE event=?", (event,)).fetchone():
                return False
            digest = hashlib.sha256()
            for array in (h, pad):
                digest.update(str((array.shape, array.dtype.str)).encode())
                digest.update(np.ascontiguousarray(array).data)
            signature = digest.hexdigest()
            old = self.db.execute("SELECT rowid FROM awards WHERE signature=? AND (event IS NULL OR ? IS NULL) LIMIT 1", (signature, event)).fetchone()
            if old is not None:
                if event is not None:
                    self.db.execute("UPDATE awards SET event=? WHERE rowid=?", (event, old[0]))
                return False
        else:
            if len(self.lives) >= self.k and score < self.lives[-1][0]:
                return False
            eyes = life.get("e", life["h"])[rows]
            stride = max(1, (len(pad) + 15) // 16)
            priority = hashlib.blake2b(pad.tobytes() + eyes[::stride].tobytes(), digest_size=8).digest()
            for i, (old_score, old) in enumerate(self.lives):
                if np.array_equal(old["pad"], pad) and np.array_equal(old["h"], h):
                    if old_score >= score:
                        return False
                    self.lives.pop(i)
                    break
            else:
                if len(self.lives) >= self.k:
                    low = self.lives[-1][0]
                    worst = min((i for i, (v, _) in enumerate(self.lives) if v == low), key=lambda i: self.lives[i][1]["priority"])
                    if score == low and priority <= self.lives[worst][1]["priority"]:
                        return False
                    self.lives.pop(worst)
        clip = {key: v[rows] for key, v in life.items() if key in TAPE or key in ("ret", "goal_trace")}
        if not award:
            clip = {key: v.copy() for key, v in clip.items()}
        if "comparison" in clip:
            if award:
                clip["comparison"] = clip["comparison"].copy()
            clip["comparison"][..., -1] = 0
        if award:
            name = os.urandom(16).hex() + ".pt"
            publish({k: torch.from_numpy(v) for k, v in clip.items()}, self.directory / name)
            self._insert((event, signature, name, len(h), int("goal_trace" in clip), float(score), int(life.get("objective_count", 0))))
        else:
            self.lives.append((float(score), clip | {"priority": priority}))
            self.lives.sort(key=lambda x: -x[0])
        return True

    def record(self, tape, body, lo, end, gamma, pay, award=False):
        if self.prices is not None and not tape.marked:
            raise ValueError("next-event rehearsal requires confirmed objective markers")
        if award and self.prices is None:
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
        life = {key: tape.read(key, k, body) for key in TAPE}
        if tape.meta.get("aim") and tape.goal_trace is not None:
            life["goal_trace"] = tape.goal_trace[k, body]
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
        life["ret"] = returns(life["rew"], life["cut"], life["lid"], gamma, life["ok"], life["won"], self.prices)
        scores = life["ret"] if self.prices is None else np.nansum(life["ret"], axis=-1)
        peak = int(np.argmax(scores))
        accepted = self.offer(float(scores[peak]) + 100 * award, life, end - lo if award else peak)
        return life.get("event", True) if accepted else False

    def windows(self, rng, B, T, P=EFF, recent=()):
        if self.k <= 0:
            return None
        ordinary = [life for _, life in self.lives if len(life["h"]) >= P + T + 1]
        if not ordinary and not self.available:
            return None
        out = {key: [] for key in tuple(TAPE) + ("ret",)}
        if self.traced or any("goal_trace" in life for life in ordinary):
            out["goal_trace"] = []
        latest = []
        for event in recent:
            row = self.db.execute("SELECT sample FROM awards WHERE event=?", (json.dumps(event, separators=(",", ":")),)).fetchone()
            if row and row[0] is not None:
                latest.append(row[0])
                if len(latest) == B:
                    break
        for j in range(B):
            target = j < len(latest) or (self.available and rng.random() < .5)
            if j < len(latest):
                index = len(ordinary) + latest[j] - 1
            elif target:
                index = len(ordinary) + rng.integers(self.available)
            else:
                index = rng.integers(len(ordinary) + self.available)
            if index < len(ordinary):
                l = ordinary[index]
            else:
                record = self.db.execute("SELECT * FROM awards WHERE sample=?", (int(index - len(ordinary) + 1),)).fetchone()
                l = self._open(self.directory, record)
            n = len(l["h"])
            if target and self.prices is not None and j >= len(latest):
                target = rng.random() < .5
            s = max(0, n - T - 1) if target or n < P + T + 1 else int(rng.integers(P, n - T))
            rows = np.arange(s - P, s + T + 1)
            idx = rows.clip(0, n - 1)
            missing = (rows < 0) | (rows >= n)
            for key in out:
                if key == "goal_trace" and key not in l:
                    value = np.zeros((len(rows), Goals.width + 1), np.float16)
                elif s >= P and s + T < n:
                    value = l[key][s - P:s + T + 1].copy()
                else:
                    value = l[key][idx]
                    value[missing] = {"lid": -1, "cut": True}.get(key, 0)
                out[key].append(value)
        return stack_replay(out)


@torch.no_grad()
def vtrace(v, r, disc, rho, lam=0.95, rho_bar=1.0, c_bar=1.0):
    rc, cc = rho.clamp(max=rho_bar), lam * rho.clamp(max=c_bar)
    delta = rc * (r + disc * v[:, 1:] - v[:, :-1])
    vs = v[:, :-1] + discounted_sum(delta, disc * cc)
    return vs, r + disc * torch.cat([vs[:, 1:], v[:, -1:]], 1) - v[:, :-1]


def goal_context(net, bt, h, P, base=None):
    goals = getattr(net, "goals", None)
    if goals is None or "intent" not in bt or not bt["intent"][:, P:].any():
        return None
    intent, age = bt["intent"][:, P:].long(), bt["age"][:, P:].long()
    ticks = torch.arange(h.shape[1], device=h.device)[None]
    redraws = (bt["intent"] != 0) & (bt["age"] == 0)
    start = torch.where(redraws, ticks, -1).cummax(1).values[:, P:]
    at = start.clamp(min=0)
    bodies = torch.arange(h.shape[0], device=h.device)[:, None]
    active = intent != 0
    choice = (intent - 1).clamp(0, goals.choices - 1)
    broken = ~bt["ok"][:, :-1] | bt["cut"][:, :-1] | (bt["lid"][:, 1:] != bt["lid"][:, :-1])
    breaks = F.pad(broken.long().cumsum(1), (1, 0))
    found = ((start >= 0) & (ticks[:, P:] - start == age)
             & (bt["intent"][bodies, at] == intent) & (breaks[:, P:] == breaks[bodies, at]))
    if goals.skills is not None:
        option = intent - goals.choices - 1
        count = goals.skills.choices
        supported = (option >= 0) & (option < 2 * count)
        found &= supported & (age < torch.where(option < count, goals.span, goals.far_span))
        local = h[:, P:]
        if base is None:
            base = net.act(local[:, :-1], eff_of(bt["pad"])[:, P - 1:-2], bt["rs"][:, P:-1])
        effect = goals.skills.effect(local[:, :-1], option[:, :-1].remainder(count), age[:, :-1], base) * found[:, :-1, None]
        pick = goals.skill_value.choose(local, goals.skills)
        trace = bt.get("goal_trace")
        if trace is not None:
            trace = trace[:, P:].detach().float().nan_to_num()
        if goals.dynamics is not None and goals.patch_query is None and trace is not None:
            bonus = trace[..., :2 * count]
            bonus = torch.where((found & (age == 0))[..., None] & bonus.isfinite(), bonus, 0.)
            pick = (pick.clamp_min(1e-12).log() + bonus).softmax(-1)
        pick_lp = pick.gather(-1, option.clamp(0, 2 * count - 1)[..., None]).squeeze(-1).clamp_min(1e-12).log()
        redraw = found & (age == 0)
        pick_ent = -(pick * pick.clamp_min(1e-12).log()).sum(-1)
        aim = None
        if goals.aim is not None and trace is not None:
            inputs = torch.where(found[:, :-1, None], trace[:, :-1, 16:26], 0.)
            if goals.revision is not None:
                inputs[..., 9] *= trace[:, :-1, 58] != 1
            aim = (goals, inputs)
            guided = goals.aimed(base + effect, inputs[..., :9], inputs[..., 9])
            effect = torch.where(found[:, :-1, None], guided - base, 0.)
            selected = (trace[..., 26] == 1) & redraw
            patch = goals.patch_policy(local, trace[..., 28:48].unflatten(-1, (2, 10)),
                                       None if "task" not in bt else bt["task"][:, P:],
                                       None if "comparison" not in bt else bt["comparison"][:, P:])
            index = trace[..., 27].long().clamp(0, 1)
            patch_log = patch.clamp_min(1e-12).log()
            pick_lp = pick_lp + patch_log.gather(-1, index[..., None]).squeeze(-1) * selected
            pick_ent = pick_ent - (patch * patch_log).sum(-1) * selected
        pick_lp = torch.where(redraw, pick_lp, 0.)
        pick_mu = torch.where(redraw, bt["intent_lp"][:, P:].float(), 0.)
        pick_ent = pick_ent * redraw
        if goals.revision is not None and trace is not None:
            for version in range(1, goals.revision.version + 1):
                compared = found & (trace[..., 57] == version) & (trace[..., 59] < 0)
                if compared.any():
                    events = trace[compared]
                    contrast = goals.revision.contrast(events[..., 28:48].unflatten(-1, (2, 10)), events[..., 27].long()) if version == 2 else None
                    p = goals.revision.prob(local[compared], events[..., 60:65], version=version, contrast=contrast)
                    pick_lp[compared] += torch.where(events[..., 58] == version, p.log(), torch.log1p(-p))
                    pick_mu[compared] += events[..., 59]
                    pick_ent[compared] -= p * p.log() + (1 - p) * torch.log1p(-p)
        return {"effect": F.pad(effect, (0, 0, 0, 1)), "value": local, "valid": ~active | found, "aim": aim,
                "pick_lp": pick_lp, "pick_mu": pick_mu, "pick_ent": pick_ent}
    found &= intent <= goals.choices
    current = goals.goal(bt["e"][:, P:])
    desired = goals.target(h[bodies, at], goals.goal(bt["e"][bodies, at]), choice)
    effect = goals.effect(h[:, P:], current, desired) * (active & found)[..., None]
    held = active & found & (age > 0)
    value = h[:, P:] + goals.value((desired - current).detach()) * held[..., None]
    pick = goals.choose(h[:, P:])
    redraw = active & found & (age == 0)
    pick_lp = pick.gather(-1, choice[..., None]).squeeze(-1).log()
    return {"effect": effect, "value": value, "valid": ~active | found,
            "pick_lp": torch.where(redraw, pick_lp, 0.0), "pick_mu": torch.where(redraw, bt["intent_lp"][:, P:].float(), 0.0),
            "pick_ent": -(pick * pick.log()).sum(-1) * redraw}


def repeated_pads(bt, pad, P, T):
    prev, now = slice(P - 1, P + T - 1), slice(P, P + T)
    repeat = (pad[:, now] == pad[:, prev]).all(-1) & (bt["lid"][:, now] == bt["lid"][:, prev]) & bt["ok"][:, prev] & ~bt["cut"][:, prev]
    if bt["mu"].shape[-1] in (STICK + 8, NA + 1):
        s = bt["mu"][:, now, -1]
        repeat &= torch.isnan(s) | ((s > 0) & (s < 1))
    return repeat


def parts(net, th, bt, P, gamma, executed_credit=False):
    h, pad = bt["h"].float(), bt["pad"]
    cue = getattr(getattr(net, "goals", None), "cue", None)
    task = bt.get("task")
    if cue is not None and task is not None:
        h = net.with_task(h, task)
    if pad.shape[-1] == 8:
        pad = F.pad(pad, (0, NB - 7), value=255)
    T = h.shape[1] - P - 1
    bits = ((pad[..., 1:] > 0) & (pad[..., 1:] != 255)).float()
    ef = bits.unfold(1, EFF, 1)[:, P - EFF:P - EFF + T].transpose(-1, -2).flatten(-2)
    rs = bt["rs"].float() if "rs" in bt else torch.zeros(*h.shape[:2], 2, device=h.device)
    base_lg = net.act(h[:, P:P + T], ef, rs[:, P:P + T])
    context = goal_context(net, bt, h, P, base_lg)
    lg = base_lg if context is None else base_lg + context["effect"][:, :-1]
    prompt = None
    if cue is not None and task is not None:
        incoming, status = pad[:, P - 1:P + T - 1], task[:, P:P + T, 16:18]
        view = bt["e"][:, P:P + T]
        lg = cue.tilt(lg, incoming, status, view)
        prompt = (cue, incoming, status, view)
    vin = h[:, P:] if context is None else context["value"]
    vlg, v = net.critic(vin, th, rs[:, P:])
    a = pad[:, P:P + T]
    lid, cut = bt["lid"], bt["cut"]
    same = lid[:, P + 1:P + T + 1] == lid[:, P:P + T]
    sw = bt["fresh"][:, P:P + T]
    repeat = repeated_pads(bt, pad, P, T) if executed_credit else None
    lp = logp(lg, a, sw, repeat)
    valid = bt["ok"][:, P:P + T] & ~cut[:, P:P + T] & same
    physical = valid
    pick_lp = pick_mu = pick_ent = torch.zeros_like(lp)
    if context is not None:
        pick_lp, pick_mu, pick_ent = (context[k][:, :-1] for k in ("pick_lp", "pick_mu", "pick_ent"))
        valid = valid & context["valid"][:, :-1] & torch.isfinite(pick_mu)
        lp = lp + pick_lp
    continuing = same & ~cut[:, P + 1:P + T + 1]
    return dict(h=h, cue=prompt, ef=ef, rs=rs[:, P:P + T], base_lg=base_lg, lg=lg, vin=vin, vlg=vlg, v=v, a=a, sw=sw, repeat=repeat, lp=lp, pick_lp=pick_lp, pick_mu=pick_mu, pick_ent=pick_ent, f=bt["lit"][:, P:P + T], aim=None if context is None else context.get("aim"),
                valid=valid, physical=physical, r=bt["rew"][:, P + 1:P + T + 1].float() * same,
                continuing=continuing, disc=gamma * continuing.float())


def permuted(rows, shuffle):
    gen = shuffle if isinstance(shuffle, torch.Generator) else None
    return rows[torch.randperm(len(rows), device=rows.device, generator=gen)]


def policy_credit(adv, mask, shuffle):
    if shuffle:
        adv = adv.clone()
        values = adv[mask]
        adv[mask] = permuted(values, shuffle)
    return adv


def goal_practice(goals, bt, q, P, shuffle):
    e = bt["e"]
    n, length = e.shape[:2]
    b = torch.arange(n, device=e.device)[:, None]
    t = torch.arange(P, length - 1, device=e.device)[None]
    dt = torch.randint(2, goals.span + 2, (n, t.shape[1]), device=e.device)
    far = None
    if goals.far is not None:
        far = torch.rand(dt.shape, device=e.device) < .5
        dt = torch.where(far, goals.far_span, dt)
    future = t + dt
    inside = future < length
    future = future.clamp(max=length - 1)
    bad = ~bt["lit"] | ~bt["ok"] | bt["cut"]
    cumulative = F.pad(bad.long().cumsum(1), (1, 0))
    valid = inside & (cumulative[b, future] == cumulative[:, P:-2]) & bt["lit"][b, future] & ~bt["cut"][b, future]
    valid &= bt["lid"][b, future] == bt["lid"][:, P:-1]
    valid &= e[:, P:-1].ne(0).any(-1) & e[b, future].ne(0).any(-1)
    target = e[b, future]
    if shuffle:
        target = target.clone()
        for group in ((valid,) if far is None else (valid & far, valid & ~far)):
            rows = target[group]
            target[group] = permuted(rows, shuffle)
    score = lambda logits: logp(logits, q["a"], q["sw"], q["repeat"])
    return goals.practice(bt["h"][:, P:-1], e[:, P:-1], target, q["base_lg"], score, valid, far), valid.sum()


def worker_check(goals, bt, q, P, shuffle):
    trace = bt.get("goal_trace")
    if trace is None:
        return q["lg"].new_zeros(()), {}
    b, draw = ((bt["intent"][:, P:] > 0) & (bt["age"][:, P:] == 0)).nonzero(as_tuple=True)
    pair = b[:-1] == b[1:]
    b, start, end = b[:-1][pair], draw[:-1][pair] + P, draw[1:][pair] + P
    if not len(start):
        return q["lg"].new_zeros(()), {}
    duration = end - start
    steps = torch.arange(duration.max(), device=b.device)
    used = steps < duration[:, None]
    t = torch.minimum(start[:, None] + steps, end[:, None] - 1)
    j, body = t - P, b[:, None]
    mu = bt["mu"][body, t]
    trace = trace.detach().float()
    delta, distance = trace[body, t, :-1], trace[b, end, -1]
    ok = q["valid"][body, j] & q["f"][body, j] & (bt["age"][body, t] == steps) & (bt["intent"][body, t] == bt["intent"][b, start, None])
    ok &= (q["a"][body, j] != 255).all(-1) & mu.isfinite().all(-1) & (mu[..., :STICK].sum(-1) > 0) & delta.isfinite().all(-1)
    keep = (ok | ~used).all(-1) & bt["lit"][b, end] & ~bt["cut"][b, end] & distance.isfinite()
    prev = start - 1
    keep &= bt["ok"][b, prev] & ~bt["cut"][b, prev] & (bt["lid"][b, prev] == bt["lid"][b, start])
    if not keep.any():
        return q["lg"].new_zeros(()), {}
    b, t, j, delta, distance, mu = body[keep], t[keep], j[keep], delta[keep], distance[keep, None], mu[keep]
    used, duration = used[keep], duration[keep]
    logits = q["base_lg"][b, j].detach() + goals.effect(bt["h"][b, t].detach(), 0., delta)
    repeats = repeated_pads(bt, bt["pad"], P, q["lp"].shape[1])[b, j]
    a, sw = q["a"][b, j], q["sw"][b, j]
    lp = logp(logits, a, sw, repeats)
    weight = ((lp.detach() - logp_probs(mu.detach(), a, sw, repeats)) * used).sum(-1).clamp(max=0).exp()
    before = delta.norm(dim=-1)
    credit = (before - distance) / (before + distance).clamp_min(1e-6)
    if shuffle:
        for length in duration.unique():
            group = (duration == length).nonzero(as_tuple=True)[0]
            credit[group] = credit[permuted(group, shuffle)]
    loss = -(weight[:, None] * credit * lp * used).sum() / used.sum()
    return loss, {"worker_attempts": len(credit), "worker_progress": float(credit[:, 0].mean()), "worker_weight": float(weight.mean())}


def event_value_loss(net, logits, targets):
    prices = torch.as_tensor(net.objective_prices, device=logits.device, dtype=torch.float32)
    known = targets.isfinite() & (prices > 0)
    probability = (targets.masked_fill(~known, 0.) / prices.masked_fill(prices == 0, 1.)).clamp(0., 1.)
    return (F.binary_cross_entropy_with_logits(net.event_logits(logits), probability, reduction="none") * known).sum(-1)


def retention_kl(net, prior_logits, bt, q, P):
    known = q["a"][..., 1:] != 255
    kl = kl_probs(probs(prior_logits), q["base_lg"], known)
    goals = getattr(net, "goals", None)
    if goals is None or bt["pad"].shape[-1] != 1 + NB:
        return kl
    prev = bt["pad"][:, P - 1:-2]
    redraw = q["valid"] & q["f"] & (q["pick_lp"] < 0) & (q["pick_mu"] < 0) & known.all(-1)
    redraw &= bt["ok"][:, P - 1:-2] & ~bt["cut"][:, P - 1:-2] & (bt["lid"][:, P - 1:-2] == bt["lid"][:, P:-1])
    redraw &= (prev[..., 0] < STICK) & (prev[..., 1:] != 255).all(-1)
    if not redraw.any():
        return kl
    h, e = bt["h"][:, P:-1][redraw].float(), bt["e"][:, P:-1][redraw]
    z = goals.goal(e)
    pick = goals.choose(h)
    conditional = q["base_lg"][redraw][:, None] + goals.effect(h[:, None], z[:, None], goals.candidates(h, z))
    with torch.no_grad():
        old = prior_logits[redraw][:, None].expand(-1, 4, -1)
        drawn, switch = sample(old)
        incoming = prev[redraw][:, None]
        pads = torch.where(switch[..., None], drawn, incoming)
        repeat = (pads == incoming).all(-1)
        old_lp = logp(old, pads, switch, repeat)
    pads = pads[:, :, None].expand(-1, -1, pick.shape[-1], -1)
    lp = logp(conditional[:, None].expand(-1, 4, -1, -1), pads, switch[:, :, None], repeat[:, :, None])
    log_ratio = (pick.clamp_min(1e-12).log()[:, None] + lp).logsumexp(-1) - old_lp
    kl[redraw] = (log_ratio.expm1() - log_ratio).mean(-1)
    return kl


def curiosity(net, th, bt, q, rho, P, lam, cur, decided):
    T = q["lp"].shape[1]
    seen = bt["lit"][:, P + 1:P + T + 1]
    err = net.nov(bt["e"][:, P + 1:P + T + 1])
    fit = (err * seen).sum() / seen.sum().clamp(min=1)
    mean = max(cur["mean"] or float(fit.detach()), 1e-8)
    r = (err.detach() / mean - 1.0).clamp(0.0, 10.0) * seen
    vlg = net.nv(q["vin"].float())
    going = ~bt["first"][:, P + 1:P + T + 1]
    vs, adv = vtrace(th.mean(vlg).detach(), r, cur["gamma"] * going.float(), rho * going, lam)
    l_v = (th.loss(vlg[:, :-1], vs) * going).sum() / going.sum().clamp(min=1)
    sd = float(adv[decided].std()) if int(decided.sum()) > 1 else 0.0
    return adv / max(cur["sd"] or sd, 1e-6), fit + l_v, {"cur_err": float(fit.detach()), "cur_r": float(r.sum() / seen.sum().clamp(min=1)),
                                                      "cur_r_max": float(r.max()), "cur_v": float(vs.mean()), "cur_adv_sd_batch": sd}


def rl_loss(net, prior, th, bt, P, gamma=0.995, lam=0.95, scale=1.0, ent_w=3e-3, kl_w=0.02, adv_sd=1.0, executed_credit=False, shuffle=False, bootstrap=None, hp=None, practice_w=0.0, cur=None):
    q = parts(net, th, bt, P, gamma, executed_credit)
    bt = bt | {"h": q["h"]}
    mu = bt["mu"][:, P:P + q["lp"].shape[1]]
    logged = torch.isfinite(mu).all(-1) & (mu[..., :STICK].sum(-1) > 0) & torch.isfinite(q["pick_mu"])
    q["valid"] = q["valid"] & logged
    lmu = logp_probs(mu, q["a"], q["sw"], q["repeat"]) + q["pick_mu"]
    rho = torch.where(logged, (q["lp"].detach() - lmu).clamp(max=20).exp(), 0.0)
    vm, dm = q["valid"].float(), (q["valid"] & q["f"]).float()
    nv, nd = vm.sum().clamp(min=1.0), dm.sum().clamp(min=1.0)
    if getattr(net, "objective_first", False):
        if bootstrap is not None:
            raise ValueError("scalar bootstrap calibration cannot represent the two event continuations")
        prices = net.objective_prices
        objective, progress = event_flags(q["r"], bt["won"][:, P + 1:], prices)
        v = net.event_values(q["vlg"].detach())
        future = q["continuing"] & ~objective
        if "win_before_end" in bt:
            closed = bt["win_before_end"][:, P:-1]
        else:
            closed = torch.where(objective, 1., torch.where(bt["cut"][:, P + 1:], 0., torch.nan))
        obj_vs = prices[0] * closed
        known = obj_vs.isfinite()
        obj_adv = torch.where(known, obj_vs - v[:, :-1, 0], 0.)
        prog_vs, prog_adv = vtrace(v[..., 1], prices[1] * progress, gamma * (future & ~progress), rho * vm, lam)
        vs, adv = obj_vs.nan_to_num() + prog_vs, obj_adv + prog_adv
        value_loss = event_value_loss(net, q["vlg"][:, :-1], torch.stack((obj_vs, prog_vs), -1))
    else:
        vs, adv = vtrace(q["v"].detach(), q["r"], q["disc"], rho * q["valid"], lam)
        value_loss = th.loss(q["vlg"][:, :-1, 0], vs) + th.loss(q["vlg"][:, :-1, 1], vs)
    l_v = (value_loss * vm).sum() / nv
    actor_adv = adv
    if bootstrap is not None:
        v = bootstrap["slope"] * q["v"].detach() + bootstrap["intercept"]
        _, actor_adv = vtrace(v, q["r"], q["disc"], rho * q["valid"], lam)
    kl = torch.zeros_like(q["lp"])
    if kl_w:
        if getattr(getattr(net, "goals", None), "skills", None) is not None:
            behavior = torch.where(logged[..., None], mu, probs(q["lg"]).detach())
            kl = kl_probs(behavior, q["lg"], q["a"][..., 1:] != 255)
            ratio = torch.where(logged, q["pick_lp"] - q["pick_mu"], 0.)
            choice_kl = ratio.clamp(max=15).expm1() - ratio
            if "comparison" in bt:
                choice_kl = choice_kl.masked_fill(bt["comparison"][:, P:-1, -1] != 0, 0.)
            kl = kl + choice_kl
        else:
            with torch.no_grad():
                prior_logits = prior.act((bt["h"] if hp is None else hp)[:, P:-1].float(), q["ef"], q["rs"])
            kl = retention_kl(net, prior_logits, bt, q, P)
    credit, l_cur, st_cur = actor_adv / adv_sd, 0.0, {}
    if cur is not None:
        adv_i, l_cur, st_cur = curiosity(net, th, bt, q, rho, P, lam, cur, dm.bool())
        credit = credit + cur["w"] * adv_i
    credit = policy_credit(credit, dm.bool(), shuffle)
    l_pg = -(rho.clamp(max=1.0) * credit * q["lp"] * dm).sum() / nd
    ent = entropy(q["lg"], q["a"][..., 1:] != 255) + q["pick_ent"]
    l_ent, l_kl = -(ent * dm).sum() / nd, (kl * dm).sum() / nd
    loss = l_v + l_pg + ent_w * l_ent + kl_w * l_kl + l_cur
    with torch.no_grad():
        ps = policy(q["lg"])[0]
        st = st_cur | {"v_loss": float(l_v), "pg": float(l_pg), "ent": float((ent * dm).sum() / nd), "kl": float(l_kl), "rho_mean": float((rho * dm).sum() / nd),
                       "v_mean": float((q["v"][:, :-1] * vm).sum() / nv), "vs_max": float(vs.max()), "r_sum": float((q["r"] * vm).sum()),
                       "p_still": float((ps[..., STILL] * dm).sum() / nd), "decisions": float(dm.sum()), "adv_sd_batch": float(adv[dm > 0].std()) if int(dm.sum()) > 1 else 0.0}
    if getattr(getattr(net, "goals", None), "skills", None) is not None:
        option_loss, stats = net.goals.skill_value.experience(net.goals, bt, P, q, shuffle)
        motor = net.goals.skills.rehearse(bt["h"][:, P:-1], q, (net.goals.span, net.goals.far_span), shuffle)
        loss = loss + option_loss + practice_w * motor
        st.update(stats, motor_loss=float(motor.detach()))
        if net.goals.revision is not None:
            revision, stats = net.goals.revision.experience(bt, P, q, shuffle)
            loss = loss + revision
            st.update(stats)
        if net.goals.affordance is not None:
            approach, stats = net.goals.affordance.experience(bt, P, q, shuffle)
            loss = loss + approach
            st.update(stats)
        if net.goals.patch_query is not None and bt.get("teach_once") and "goal_trace" in bt:
            trace, pairs = bt["goal_trace"][:, P:-1], bt["comparison"][:, P:-1]
            taught = (pairs[..., -1] != 0) & (trace[..., 26] == 1) & q["valid"]
            if taught.any():
                row = trace[taught].float()
                pred = net.goals.patch_policy(q["h"][:, P:-1][taught], row[:, 28:48].unflatten(-1, (2, 10)),
                                              bt["task"][:, P:-1][taught], pairs[taught])[:, 1]
                chosen = row[:, 56].exp().clamp(0, 1)
                target = torch.where(row[:, 27] == 1, chosen, 1 - chosen)
                if shuffle:
                    target = permuted(target, shuffle)
                loss = loss + F.binary_cross_entropy(pred.clamp(1e-6, 1 - 1e-6), target)
                st["teacher_pairs"] = int(taught.sum())
        if net.goals.dynamics is not None and net.goals.patch_query is None:
            dynamics, stats = net.goals.dynamics.experience(bt, P, shuffle)
            utility = net.goals.dynamics.value_loss(net.goals, bt, P, q)
            loss = loss + practice_w * dynamics + utility
            st.update(stats, utility_loss=float(utility.detach()))
    elif practice_w and getattr(net, "goals", None) is not None:
        aux, samples = goal_practice(net.goals, bt, q, P, shuffle)
        worker, stats = worker_check(net.goals, bt, q, P, shuffle)
        loss = loss + practice_w * (aux + worker)
        st.update(stats)
        st.update(goal_practice=float(aux.detach()), goal_pairs=int(samples))
    if getattr(net, "objective_first", False):
        observed = known & q["valid"]
        st.update(objective_rows=int(observed.sum()), objective_targets=float(obj_vs.nan_to_num()[observed].sum() / observed.sum().clamp_min(1)),
                  progress_targets=float((prog_vs * vm).sum() / nv))
    return loss, st, vs.detach(), q["valid"]


def sil_loss(net, th, bt, P, scale=1.0, executed_credit=False, shuffle=False):
    q = parts(net, th, bt, P, 1.0, executed_credit)
    bt = bt | {"h": q["h"]}
    R = bt["ret"][:, P:P + q["lp"].shape[1]].float()
    if getattr(net, "objective_first", False):
        if R.ndim != 3 or R.shape[-1] != 2:
            raise ValueError("next-event rehearsal needs one stored target per component")
        value_loss = torch.zeros_like(q["lp"])
        advantage = R - net.event_values(q["vlg"][:, :-1].detach())
        gap = advantage.masked_fill(~R.isfinite(), 0.).sum(-1).clamp(min=0.)
        vm = (q["valid"] & R.isfinite().any(-1)).float()
        scale = max(scale, net.objective_prices[0])
    else:
        value_loss = th.loss(q["vlg"][:, :-1, 0], R) + th.loss(q["vlg"][:, :-1, 1], R)
        gap = (R - q["v"][:, :-1].detach()).clamp(min=0.0)
        vm = (q["valid"] & (gap > 0)).float()
    credit = policy_credit(gap, q["valid"] & q["f"], shuffle)
    dm = (q["valid"] & q["f"] & (credit > 0)).float()
    l_pi = -(credit / scale * q["lp"] * dm).sum() / dm.sum().clamp(min=1.0)
    l_v = (value_loss * vm).sum() / vm.sum().clamp(min=1.0)
    loss = l_pi + 0.5 * l_v
    stats = {"sil_pi": float(l_pi.detach()), "sil_v": float(l_v.detach()), "sil_rows": float(dm.sum())}
    if getattr(getattr(net, "goals", None), "skills", None) is not None:
        motor = net.goals.skills.rehearse(bt["h"][:, P:-1], q, (net.goals.span, net.goals.far_span), shuffle)
        loss = loss + .1 * motor
        stats["recalled_motor_loss"] = float(motor.detach())
    return loss, stats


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


