"""The player: eyes that know how far things are, a map in the head of what is out of sight, a mind that picks what to go for, hands on the gamepad.
One net with one set of weights for every game and every body. What a game wants and what its buttons do comes in as words, never as weights.

Places are in the heading frame of yard/sight.py (right, forward where the picture looks, up), from the player's feet, in body heights."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from yard.sight import ASINH, REG, SINH, Heads, Norm, Sight, again, mlp, ray_of, spin, swing, wave
from yard.stage import AHEAD, SEG

BUTTONS = ["a", "b", "x", "y", "l", "r", "zl", "zr", "start", "select", "up", "down", "left", "right"]  # as in yard/stage.py after the four stick numbers
NB, WAYS, PUSH = len(BUTTONS), 24, 2  # stick: rest, or one of 24 ways, half or fully pushed
STICK, TURNS = 1 + WAYS * PUSH, 5  # the other stick: -1 -0.5 0 0.5 1 across and up
PATCHES = 300  # of the picture, 15 rows of 20
AIM, BEHIND = STICK + 2 * TURNS + NB, 4
FEAT, WORDS, LONG, SIGNS = 192, 768, 320, 96  # numbers kept of a place in the map; numbers of a word; words in a booklet at most; words read off the screen at most
FORE = ["gain soon", "gain later", "hurt soon", "death soon"]
FELT = ["gained just now", "hurt just now", "died just now", "how well I am", "how much of the game is done"]
EVENTS = ["gained", "hurt", "died", "small good thing"]


# ---- the gamepad as choices
def stick_goal(x, y):
    """A stick position as weights over the choices, shared by its neighbours."""
    a, r = torch.atan2(x, y) / (2 * math.pi) * WAYS % WAYS, (x * x + y * y).sqrt()
    i, f = a.floor().long(), a - a.floor()
    out = torch.zeros(*x.shape, STICK, device=x.device)
    rest = (r < 0.2).float()
    out[..., 0] = rest
    push = (r > 0.75).long()
    for k, w in ((i % WAYS, 1 - f), ((i + 1) % WAYS, f)):
        out.scatter_add_(-1, (1 + k * PUSH + push)[..., None], ((1 - rest) * w)[..., None])
    return out


def turn_goal(x):
    """A turn of the view as weights over its five choices."""
    a = (x.clamp(-1, 1) + 1) * 2
    i = a.floor().long().clamp(0, 3)
    f = a - i
    return torch.zeros(*x.shape, TURNS, device=x.device).scatter_(-1, i[..., None], (1 - f)[..., None]).scatter_add_(-1, i[..., None] + 1, f[..., None])


def aim_of(pad):
    """What was pressed (..., 18) as chances of every choice: stick, view across, view up, buttons -> (..., AIM)"""
    return torch.cat([stick_goal(pad[..., 0], pad[..., 1]), turn_goal(pad[..., 2:4]).flatten(-2), (pad[..., 4:] > 0.5).float()], -1)


def stick_of(p):
    """Choices' chances -> a stick position: the best way, made finer by its neighbours."""
    q = p[..., 1:].unflatten(-1, (WAYS, PUSH))
    ways = q.sum(-1)
    near = ways + 0.7 * (ways.roll(1, -1) + ways.roll(-1, -1))
    i = near.argmax(-1)
    k = (i[..., None] + torch.arange(-1, 2, device=p.device)) % WAYS
    w = ways.gather(-1, k) + 1e-6
    a = (i + (w * torch.arange(-1, 2, device=p.device)).sum(-1) / w.sum(-1)) * 2 * math.pi / WAYS
    full = q.gather(-2, i[..., None, None].expand(*i.shape, 1, PUSH))[..., 0, :].argmax(-1).float()
    r = torch.where(p[..., 0] > ways.sum(-1), 0.0, 0.55 + 0.45 * full)
    return r * a.sin(), r * a.cos()


# ---- the net
class Layer(nn.Module):
    """Look round (picture and map), read the booklet, listen to each other, remember, think."""

    def __init__(self, d, h, read):
        super().__init__()
        self.n = nn.ModuleList([Norm(d) for _ in range(5)])
        self.look, self.read, self.talk, self.past, self.mix = Heads(d, h, own=False), Heads(d, h) if read else None, Heads(d, h), Heads(d, h), mlp(d)


class Show(nn.Module):
    """Everything around, laid out once for all layers to look at."""

    def __init__(self, d, h):
        super().__init__()
        self.h, self.kv, self.nk = h, nn.Linear(d, 2 * d, bias=False), Norm(d // h)

    def forward(self, x):
        k, v = (q.unflatten(-1, (self.h, -1)).transpose(-2, -3) for q in self.kv(x).chunk(2, -1))
        return self.nk(k), v


class WhatIf(nn.Module):
    """What would come of it? From the state of mind and a way of going on: where one gets to, what is gained, what hurts, and what the state of mind would then be, stretch by stretch.
    It is learned from ways that were really tried out at one and the same moment, and it is one and the same for all games."""

    def __init__(self, d, h, depth=3):
        super().__init__()
        self.part, self.when = nn.Linear(SEG * d, d), nn.Parameter(torch.randn(AHEAD // SEG, d) * 0.02)
        self.layers = nn.ModuleList([nn.ModuleList([Norm(d), Heads(d, h), Norm(d), Heads(d, h), Norm(d), mlp(d)]) for _ in range(depth)])
        self.end, self.way, self.events, self.worth, self.later = Norm(d), nn.Linear(d, 4), nn.Linear(d, len(EVENTS)), nn.Linear(d, 1), nn.Linear(d, d)

    def forward(self, mind, deeds):
        """mind (N,S,d); deeds (N,K,AHEAD,d): K ways of going on -> way (N,K,L,4): right, forward, up, how much closer (asinh of body heights); events (N,K,L,4), worth (N,K), later (N,K,L,d)"""
        (N, K), L = deeds.shape[:2], AHEAD // SEG
        x = (self.part(deeds.unflatten(2, (L, SEG)).flatten(-2)) + self.when).flatten(0, 1)
        past = torch.ones(L, L, dtype=torch.bool, device=x.device).tril()
        for n1, talk, n2, look, n3, mix in self.layers:
            y = n1(x)
            x = x + talk(y, talk.keys(y), past)
            x = x + look(n2(x).unflatten(0, (N, K)).flatten(1, 2), look.keys(mind)).unflatten(1, (K, L)).flatten(0, 1)
            x = x + mix(n3(x))
        x = self.end(x).unflatten(0, (N, K))
        return dict(way=self.way(x), events=self.events(x), worth=self.worth(x.mean(-2))[..., 0], later=self.later(x))


class Brain(nn.Module):
    def __init__(self, c=768, e=384, d=512, h=8, depth=6, near=2, free=6, span=96):
        super().__init__()
        self.cfg = dict(c=c, e=e, d=d, h=h, depth=depth, near=near, free=free, span=span)
        self.d, self.span, self.free = d, span, free
        self.what, self.feel, self.seen, self.where = nn.Linear(c, d), nn.Linear(e, d), nn.Linear(FEAT, d), nn.Sequential(nn.Linear(3 + 3 + 1 + 36, d), nn.GELU(), nn.Linear(d, d))
        self.old, self.kind = nn.Linear(2, d), nn.Parameter(torch.randn(2, d) * 0.02)
        self.near = nn.ModuleList([nn.ModuleList([Norm(d), Heads(d, h), Norm(d), mlp(d, 3)]) for _ in range(near)])
        self.words, self.means = nn.Linear(WORDS, d), nn.Linear(WORDS, d)
        self.sign, self.written = nn.Linear(48, d), nn.Parameter(torch.zeros(d))  # where a word stands on the screen
        self.slot = nn.Parameter(torch.randn(free + 4 + NB, d) * 0.02)  # free ones, stick, view, what for, how it goes, one per button
        self.body, self.push, self.deed = nn.Linear(REG * e + 8, d), nn.Linear(4, d), nn.Linear(WORDS, d, bias=False)
        self.down = nn.Parameter(torch.zeros(2, d))  # whether a button is held down just now, and was a moment before: to press again one has to let go first
        self.show, self.layers = Show(d, h), nn.ModuleList([Layer(d, h, i % 2 == 0) for i in range(depth)])
        self.given = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])  # a place one is told to go for, and one to go to next: by a grown-up, by a slower mind, by oneself
        self.end, self.what_if = Norm(d), WhatIf(d, h)
        self.stick, self.view = nn.Linear(d, STICK), nn.Linear(d, 2 * TURNS)
        self.button, self.fore, self.felt = nn.Linear(d, 1), nn.Linear(d, len(FORE)), nn.Linear(d, len(FELT))
        self.ask, self.key, self.none, self.keen = nn.Linear(d, 2 * 128), nn.Linear(d, 128, bias=False), nn.Linear(d, 2), nn.Parameter(torch.tensor(2.0))
        self.call, self.heed, self.heard, self.strict = nn.Linear(d, 128, bias=False), nn.Linear(d, 2 * 128), nn.Parameter(torch.zeros(2)), nn.Parameter(torch.tensor(2.0))  # what a word would look like, as a place's key says it; which of the words on the screen to look for
        nn.init.normal_(self.heed.weight, std=0.02)
        for m in (self.stick, self.view, self.button, self.fore, self.felt, self.none):
            nn.init.normal_(m.weight, std=0.01), nn.init.zeros_(m.bias)
        [nn.init.zeros_(m.weight) for m in self.given]

    def take(self, weights):
        """Weights of a brain that may have had fewer parts: what it did not have begins without a say."""
        lacks = self.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in weights.items()}, strict=False)
        assert not lacks.unexpected_keys, lacks.unexpected_keys
        for k in lacks.missing_keys:
            nn.init.zeros_(self.get_parameter(k))
        return lacks.missing_keys

    def places(self, p):
        far = p.norm(dim=-1, keepdim=True).clamp_min(1e-3)
        return self.where(torch.cat([ASINH(p), p / far, far.log(), wave(torch.stack([torch.atan2(p[..., 0], p[..., 1]) / math.pi, p[..., 2] / far[..., 0], ASINH(p[..., 2], 1.0) / 3], -1), 6)], -1).float())

    def deeds(self, pads, means, used):
        """What is pressed, said by what it does and not by which button it is: pads (n,...,4+NB), means (n,NB,WORDS), used (n,NB)"""
        return self.push(pads[..., :4]) + torch.einsum("n...b,nbd->n...d", pads[..., 4:], self.deed(means) * used[..., None])

    def scene(self, z, ctx, place, seen, spot, age, there, said=None, sign_at=None, sign_there=None):
        """One list of everything around: the picture's patches now, the map, the words that stand on the screen. z (m,P,c) ctx (m,P,e) place (m,P,3); seen (m,M,FEAT) spot (m,M,3) age (m,M) there (m,M) whether that place of the map is filled;
        said (m,SIGNS,d): what words() makes of the words read, sign_at (m,SIGNS,4): middle, width and height of a word's line on the screen, sign_there (m,SIGNS)"""
        m, dev = len(z), z.device
        if said is None:
            said, sign_at, sign_there = torch.zeros(m, SIGNS, self.d, device=dev), torch.zeros(m, SIGNS, 4, device=dev), torch.zeros(m, SIGNS, dtype=torch.bool, device=dev)
        said = (said + self.sign(wave(sign_at, 6)).to(said.dtype) + self.written.to(said.dtype)) * sign_there[..., None]
        return torch.cat([again(self._now, z, ctx, place), again(self._map, seen, spot, age, there), said.to(ctx.dtype)], 1), torch.cat([torch.ones(*z.shape[:2], dtype=torch.bool, device=dev), there, sign_there], 1)

    def _now(self, z, ctx, place):
        x = self.what(z) + self.feel(ctx) + self.places(place).to(ctx.dtype) + self.kind[0].to(ctx.dtype)
        for n1, talk, n2, mix in self.near:
            y = n1(x)
            x = x + talk(y, talk.keys(y))
            x = x + mix(n2(x))
        return x

    def _map(self, seen, spot, age, there):
        x, age = self.seen(seen), age.masked_fill(~there, 0).float()
        return (x + self.places(spot).to(x.dtype) + self.old(torch.stack([torch.log1p(age) / 5, torch.exp(-age / 10)], -1)).to(x.dtype) + self.kind[1].to(x.dtype)) * there[..., None]

    def forward(self, scene, there, body, pads, down, given, words, read, means, used, tq, tk, mask, take=None):
        """scene (n*T, L, d), there (n*T, L); body (n,T,REG*e+8), pads (n,T,4+NB) pressed some moments ago; down (n,T,NB,2): the buttons that are down now, and were a moment before; given (n,T,2,4): places one is told, as everywhere from the feet in body heights, and whether one is told; words (n,W,WORDS), read (n,W) which are words; means (n,NB,WORDS), used (n,NB); tq, tk, mask: time, as in yard/sight.py"""
        n, T = body.shape[:2]
        k = torch.cat([torch.zeros(self.free + 4, self.d, device=body.device)[None].expand(n, -1, -1), self.means(means) * used[..., None]], 1)
        told = sum(f(self.places(given[..., i, :3]).to(body.dtype)) * given[..., i, 3:] for i, f in enumerate(self.given))
        x = (self.slot + k)[:, None] + (self.body(body) + self.deeds(pads, means, used) + told)[:, :, None]
        x = torch.cat([x[..., : self.free + 4, :], x[..., self.free + 4 :, :] + down.to(x.dtype) @ self.down.to(x.dtype)], -2)
        words, around = self.words(words), again(self.show, scene)
        hush = read[:, None, None, None, :] if read is not None else None
        for i, b in enumerate(self.layers):
            x = x + b.look(b.n[0](x).flatten(0, 1), around, there[:, None, None, :]).unflatten(0, (n, T))
            if b.read is not None:
                q = b.n[1](x).flatten(1, 2)
                x = x + b.read(q, b.read.keys(words), hush[:, 0]).unflatten(1, (T, -1))
            y = b.n[2](x).flatten(0, 1)
            x = x + b.talk(y, b.talk.keys(y)).unflatten(0, (n, T))
            y = b.n[3](x).transpose(1, 2)
            key, val = b.past.keys(y)
            key = spin(key, tk)
            if take is not None:
                key, val = take(i, key, val)
            x = x + b.past(y, (key, val), mask, tq).transpose(1, 2)
            x = x + b.mix(b.n[4](x))
        mind, names = self.end(x), self.key(scene[:, :-SIGNS])  # one can point at places, not at words
        with torch.autocast("cuda", enabled=False):
            x = mind.float()
            f = self.free
            ask = self.ask(x[..., f + 2, :]).unflatten(-1, (2, 128))
            said, on = scene[:, -SIGNS:].float().unflatten(0, (n, T)), there[:, -SIGNS:].unflatten(0, (n, T))
            what = F.normalize(self.call(said), dim=-1)
            mind_it = torch.einsum("ntac,ntlc->ntal", F.normalize(self.heed(x[..., f + 2, :]).unflatten(-1, (2, 128)), dim=-1), what).mul(8).masked_fill(~on[:, :, None], -1e4).softmax(-1) * on.any(-1)[..., None, None]
            ask = F.normalize(ask, dim=-1) + self.heard[:, None] * torch.einsum("ntal,ntlc->ntac", mind_it, what)  # look for what the words name
            key = F.normalize(names.float(), dim=-1).unflatten(0, (n, T))
            point = torch.einsum("ntac,ntlc->ntal", F.normalize(ask, dim=-1), key) * self.keen.exp()
            point = point.masked_fill(~there[:, :-SIGNS].unflatten(0, (n, T))[:, :, None], -1e4)
            point = torch.cat([point, self.none(x[..., f + 2, :])[..., None]], -1)
            return dict(stick=self.stick(x[..., f, :]), view=self.view(x[..., f + 1, :]).unflatten(-1, (2, TURNS)), button=self.button(x[..., f + 4 :, :])[..., 0], fore=self.fore(x[..., f + 3, :]), felt=self.felt(x[..., f + 3, :]), point=point, mind=mind, key=key[:, :, :PATCHES])


# ---- the map in the head
class Map:
    """What was seen and where, for n bodies: `fine` places near by and lately, `wide` ones coarser and kept long. Places are in the frame of the life's first moment, by the eyes' own feeling of motion."""

    def __init__(self, n, dev, fine=384, wide=640, new=30):
        self.n, self.dev, self.fine, self.size, self.new = n, dev, fine, fine + wide, new
        f = lambda *s, t=torch.float32: torch.zeros(*s, device=dev, dtype=t)
        self.feat, self.spot, self.when, self.there, self.row = f(n, self.size, FEAT, t=torch.int8), f(n, self.size, 3), f(n, self.size, t=torch.long), f(n, self.size, t=torch.bool), f(n, self.size, t=torch.long)

    def forget(self, new):
        self.there[new] = False

    @torch.no_grad()
    def add(self, feat, spot, far, t, row):
        """feat (n,k,FEAT) int8, spot (n,k,3) in the life's frame, far (n,k) how far off it was seen, t: tick, row (n,k): its line in the life's list. A place seen again takes over its old line."""
        for lo, hi, base, share in ((0, self.fine, 0.35, 0.08), (self.fine, self.size, 2.5, 0.15)):
            old, there = self.spot[:, lo:hi], self.there[:, lo:hi]
            d = torch.cdist(spot, old).masked_fill(~there[:, None], 1e9)
            near = d.min(-1)
            again = near.values < base + share * far
            order = torch.where(there, self.when[:, lo:hi], -1).float()
            free = order.topk(spot.shape[1], largest=False).indices  # empty lines first, then the ones not seen for longest
            line = torch.where(again, near.indices, free) + lo
            i, j = torch.arange(self.n, device=self.dev)[:, None].expand_as(line), torch.arange(line.shape[1], device=self.dev).expand_as(line)
            last = torch.full_like(self.row, -1).scatter_reduce_(1, line, torch.where(far < 60, j, -1), "amax")  # one line, one patch: when several want the same, one of them gets all of it
            good = last.gather(1, line) == j
            i, line = i[good], line[good]
            self.feat[i, line], self.spot[i, line], self.when[i, line], self.there[i, line], self.row[i, line] = feat[good], spot[good], t, True, row[good]


def squeeze(z):
    """What the map keeps of a patch: the strongest directions of the picture net's two deepest layers."""
    return (torch.cat([z[..., 384 : 384 + FEAT // 2], z[..., 576 : 576 + FEAT // 2]], -1).float() * 10).round().clamp(-127, 127).to(torch.int8)


# ---- playing
class Player:
    """The player at work, tick by tick, for n bodies side by side."""

    def __init__(self, eyes, brain, n, dev, new=30, fast=False):
        """fast: much less work for the processor at every tick, after a minute of preparing (for long runs, and when the clock counts)"""
        self.eyes, self.n, self.dev, self.new = Sight(eyes, n, dev, k=1, fast=fast), n, torch.device(dev), new
        self.brain, d, h, s = brain.to(dev).eval(), brain.d, brain.cfg["h"], brain.slot.shape[0]
        f = lambda *s, t=torch.float32: torch.zeros(*s, device=self.dev, dtype=t)
        self.span, self.map = brain.span, Map(n, self.dev, new=new)
        self.rings, self.fast = [[f(n, s, h, self.span, d // h, t=torch.bfloat16) for _ in range(2)] for _ in brain.layers], fast
        self.mind = self._mind
        if fast:
            [torch._dynamo.mark_static_address(x) for ring in self.rings for x in ring]
            self.mind = torch.compile(self._mind, mode="reduce-overhead", dynamic=False)
        self.birth, self.t, self.fresh = f(n, t=torch.long), -1, torch.ones(n, dtype=torch.bool, device=self.dev)
        self.words, self.read, self.means, self.used = f(n, LONG, WORDS), f(n, LONG, t=torch.bool), f(n, NB, WORDS), f(n, NB)
        self.sign, self.sign_at, self.sign_there = f(n, SIGNS, WORDS), f(n, SIGNS, 4), f(n, SIGNS, t=torch.bool)
        self.given = f(n, 2, 4)
        self.pads, self.before, self.told, self.rows = f(n, 4 + NB), f(n, 4 + NB), f(BEHIND, n, 4 + NB), f(n, t=torch.long)  # what was decided last, and before: that one was pressed while the newest picture came about; what the brain is told of it, only some moments later: else it would learn to go on with whatever it did last
        self.pick = torch.Generator(device=self.dev).manual_seed(0)
        self.plan, self.fresh_plan = None, torch.ones(n, dtype=torch.bool, device=self.dev)
        self.urge, self.fresh_urge, self.patience = f(n, NB), torch.ones(n, dtype=torch.bool, device=self.dev), 0.98
        self.felt_so = f(BEHIND, n, REG * brain.cfg["e"])  # how the body felt to the eyes in the last moments

    def begin(self, i, words, read, means, used):
        """A new life for body i: its booklet and what its buttons do, in numbers (yard/words.py)."""
        self.fresh[i], self.sign_there[i] = True, False
        self.eyes.forget(i)
        self.words[i], self.read[i], self.means[i], self.used[i] = (torch.as_tensor(x, device=self.dev, dtype=a.dtype) for x, a in ((words, self.words), (read, self.read), (means, self.means), (used, self.used)))
        self.pads[i], self.before[i], self.told[:, i], self.rows[i], self.given[i], self.fresh_plan[i], self.fresh_urge[i] = 0, 0, 0, 0, 0, True, True

    def signs(self, i, page):
        """What stands on body i's screen (yard/reader.py): stays until the next page"""
        k = len(page["at"])
        self.sign_there[i] = torch.arange(SIGNS, device=self.dev) < k
        self.sign[i, :k], self.sign_at[i, :k] = (torch.from_numpy(page[q]).to(self.dev).float() for q in ("vec", "at"))

    @torch.inference_mode()
    def look(self, rgb):
        """-> what the brain gets of this moment; kept for the learner"""
        E, C, t = self.eyes, self.eyes.core, self.t + 1
        z = E.retina(torch.as_tensor(rgb).to(self.dev))
        p = self.before
        E.see(z, torch.stack([p[:, 0], p[:, 1], p[:, 4], p[:, 5], p[:, 10]], 1))
        tilt, scale, feet = E.own["tilt"], E.own["scale"], SINH(E.own["feet"])
        eye = ray_of(C.spots, tilt[:, None]) * (E.fars[t % len(E.fars)] + scale[:, None]).clamp(-4, 6).exp()[..., None]
        yaw, way = E.yaws[t % len(E.yaws)], E.ways[t % len(E.ways)]
        place = eye - feet[:, None]
        me = E.me[:, 0].flatten(1).float()  # these know what was pressed only just now; the brain is told that later, or it learns to go on with whatever it did last
        self.felt_so = torch.where((t == self.birth)[None, :, None], me[None], torch.cat([self.felt_so[1:], me[None]]))
        body = torch.cat([self.felt_so[0], ASINH(SINH(E.own["speed"], 1.0), 1.0), E.own["ground"][:, None].sigmoid(), tilt[:, :3], ASINH(feet[:, 2:3])], -1)
        k = torch.rand(self.n, eye.shape[1], device=self.dev, generator=self.pick).topk(self.new, 1).indices
        self.born = t == self.birth
        return dict(z=z[..., :768], ctx=E.ctx, place=place, body=body, yaw=yaw, way=way + swing(feet, -yaw), k=k, feat=squeeze(z.gather(1, k[..., None].expand(-1, -1, z.shape[-1]))), spot=way[:, None] + swing(eye.gather(1, k[..., None].expand(-1, -1, 3)), -yaw[:, None]), far=eye.norm(dim=-1).gather(1, k))

    def _mind(self, z, ctx, place, feat, spot, age, there, body, told, down, given, when, mask, at):
        """One tick of the brain: `at` is the place in the rings where this tick is remembered."""

        def take(i, k, v):
            a, b = self.rings[i]
            return a.index_copy_(3, at, k), b.index_copy_(3, at, v)

        scene, there = self.brain.scene(z, ctx, place, feat.float() / 40, spot, age, there, self.brain.words(self.sign), self.sign_at, self.sign_there)
        return self.brain(scene, there, body[:, None], told[:, None], down[:, None], given[:, None], self.words, self.read, self.means, self.used, when, when, mask, take)

    @torch.inference_mode()
    def act(self, rgb):
        """The next picture -> chances over the gamepad's choices, and what was thought"""
        self.map.forget(self.fresh)
        self.birth = torch.where(self.fresh, self.t + 1, self.birth)
        self.fresh[:] = False
        o = self.look(rgb)
        self.t += 1
        t = self.t
        with torch.autocast("cuda", torch.bfloat16):
            M = self.map
            spot = swing(M.spot - o["way"][:, None], o["yaw"][:, None])
            at = t % self.span
            ticks = t - (at - torch.arange(self.span, device=self.dev)) % self.span
            when = torch.tensor([t], device=self.dev)
            out = self.mind(o["z"], o["ctx"], o["place"], M.feat, spot, t - M.when, M.there, o["body"], self.told[0], torch.stack([self.pads[:, 4:], self.before[:, 4:]], -1), self.given, when, (ticks[None] >= self.birth[:, None])[:, None, None, None], when % self.span)
        self.memo = dict(o, map=torch.where(M.there, M.row, -1), age=t - self.birth)  # the map as it was used, as lines of the life's list
        row = self.rows[:, None] + torch.arange(self.new, device=self.dev)
        M.add(o["feat"], o["spot"], o["far"], t, row)
        self.rows += self.new
        self.out = {k: v[:, 0].clone() if self.fast else v[:, 0] for k, v in out.items()}
        return self.out

    @torch.inference_mode()
    def find(self, i, names):
        """Where on body i's picture is what is called so? names (k, WORDS) -> for each the patch most like it"""
        with torch.autocast("cuda", torch.bfloat16):
            says = self.brain.call(self.brain.words(torch.from_numpy(names).to(self.dev).float()))
        return (says.float() @ self.out["key"][i].float().T).argmax(-1).tolist()

    @torch.inference_mode()
    def ways(self, many):
        """Ways of going on, drawn from what the hands have in mind; the first is what they would do most likely -> pads (n, many, AHEAD, 4+NB)"""
        o, n, dev, L = self.out, self.n, self.dev, AHEAD // SEG
        rand = lambda *q: torch.rand(*q, device=dev)
        draw = lambda q, k: torch.multinomial(q.flatten(0, -2), k, replacement=True).view(*q.shape[:-1], k)
        p, v, b = o["stick"].float().softmax(-1), o["view"].float().softmax(-1), o["button"].float().sigmoid()
        # the stick: a way and how hard, kept or bent from stretch to stretch
        c = draw(p, many * L).view(n, many, L)
        c[:, 0] = p.argmax(-1, keepdim=True)
        new = rand(n, many, L) < 0.25
        new[..., 0], new[:, 0, 1:] = True, False
        c = c.gather(-1, torch.where(new, torch.arange(L, device=dev), 0).cummax(-1).values)
        ang = ((c - 1).clamp_min(0) // PUSH) * 2 * math.pi / WAYS + (rand(n, many, L) - 0.5) * 2 * math.pi / WAYS + ((rand(n, many, L) < 0.2) * torch.randn(n, many, L, device=dev) * 0.5).cumsum(-1)
        r = torch.where(c == 0, 0.0, torch.where((c - 1) % PUSH == 1, 1.0, 0.55))
        turn = (draw(v, many * L).view(n, 2, many, L).permute(0, 2, 3, 1).float() - 2) / 2 * (rand(n, many, L, 1) < torch.tensor([1.0] + [0.5] * (L - 1), device=dev)[:, None])
        press = (rand(n, many, L, NB) < b[:, None, None]) & (self.used[:, None, None] > 0)
        hold = rand(n, many, L, NB) < 0.5
        likely = hands(o, self.used)
        ang[:, 0], r[:, 0] = torch.atan2(likely[:, :1], likely[:, 1:2]), likely[:, :2].norm(dim=-1, keepdim=True)
        turn[:, 0, 0], press[:, 0, 0] = likely[:, 2:4], likely[:, 4:] > 0.5
        stretch = torch.cat([torch.stack([r * ang.sin(), r * ang.cos()], -1), turn, press.float()], -1)  # (n,K,L,18)
        ways = stretch.repeat_interleave(SEG, 2)
        first = torch.arange(AHEAD, device=dev) % SEG == 0
        ways[..., 4:] *= (hold.repeat_interleave(SEG, 2) | first[:, None]).float()
        return ways

    @torch.inference_mode()
    def ponder(self, many=48, trust=0.25):
        """Think before pressing: many ways of going on are tried out in the head; the one that promises most is begun.
        What was decided last is pressed before it. trust: how many units of promise it takes to outweigh what the hands find e times likelier. -> (n,4+NB)"""
        o, n, dev, ways = self.out, self.n, self.dev, self.ways(many)
        p, v, b = o["stick"].float().softmax(-1), o["view"].float().softmax(-1), o["button"].float().sigmoid()
        if self.plan is not None and many > 1:  # the way begun before, unless this body is new
            ways[:, 1] = torch.where(self.fresh_plan[:, None, None], ways[:, 1], torch.cat([self.plan[:, 1:], self.plan[:, -1:]], 1))
        run = torch.cat([self.pads[:, None, None].expand(-1, many, -1, -1), ways[:, :, :-1]], 2)
        with torch.autocast("cuda", torch.bfloat16):
            worth = self.brain.what_if(o["mind"], self.brain.deeds(run, self.means, self.used))["worth"].float() * 0.5  # as it was learned (yard/learn.py)
        a = aim_of(ways[:, :, 0].reshape(-1, 4 + NB)).view(n, many, -1)
        like = (a[..., :STICK] * p.clamp_min(1e-4).log()[:, None]).sum(-1) + (a[..., STICK : STICK + 2 * TURNS].unflatten(-1, (2, TURNS)) * v.clamp_min(1e-4).log()[:, None]).sum((-1, -2))
        q, w = b.clamp(1e-3, 1 - 1e-3)[:, None], a[..., STICK + 2 * TURNS :]
        like = like + ((w * q.log() + (1 - w) * (1 - q).log()) * self.used[:, None]).sum(-1)
        best = (worth + trust * like).argmax(-1)
        self.plan = ways[torch.arange(n, device=dev), best]
        self.fresh_plan[:] = False
        self.pondered = worth, like, best
        return self.plan[:, 0]

    @torch.inference_mode()
    def decide(self, dice=None, loose=0.0):
        """What the hands press now. A button that would be good some time in the next moments is never likely at any single one: the urge to press it adds up until it is strong enough, for the one button that is wanted most."""
        do, likely = hands(self.out, self.used, dice, loose), self.out["button"].float().sigmoid() * (self.used > 0)
        self.urge = self.patience * self.urge * (~self.fresh_urge)[:, None] + likely
        self.fresh_urge[:] = False
        late = (self.urge > 0.9) & F.one_hot(self.urge.argmax(-1), NB).bool()
        do[:, 4:] = ((do[:, 4:] > 0.5) | late).float()
        self.urge *= ~late.any(-1, keepdim=True)
        self.urge[do[:, 4:] > 0.5] = 0
        return do

    def pressed(self, pads, mine=None):
        """What is really pressed, and in which bodies it was this player who decided it"""
        self.before[:], self.pads[:] = self.pads.clone(), torch.as_tensor(np.asarray(pads), dtype=torch.float32, device=self.dev)
        self.told = torch.cat([self.told[1:], self.pads[None]])
        if mine is not None:
            self.fresh_urge |= ~torch.as_tensor(mine, device=self.dev)


@torch.no_grad()
def hands(out, used, dice=None, loose=0.0):
    """What to press, from the chances. loose (one number, or one for each body): 0 the likeliest, 1 drawn by chance as sure as the net is."""
    p, v, b = out["stick"].float().softmax(-1), out["view"].float().softmax(-1), out["button"].float().sigmoid()
    if torch.is_tensor(loose) or loose:
        loose = torch.as_tensor(loose, device=p.device, dtype=torch.float32).view(-1, 1)
        hot = lambda q: F.one_hot(torch.multinomial(q.flatten(0, -2), 1, generator=dice)[:, 0], q.shape[-1]).float().view_as(q)
        stick = torch.where(torch.rand(len(p), 1, device=p.device, generator=dice) < loose, hot(p), p)
        view = torch.where((torch.rand(len(p), 1, device=p.device, generator=dice) < loose)[..., None], hot(v), v)
        press = torch.where(torch.rand(b.shape, device=b.device, generator=dice) < loose, torch.rand(b.shape, device=b.device, generator=dice) < b, b > 0.5)
    else:
        stick, view, press = p, v, b > 0.5
    x, y = stick_of(stick)
    turn = (view.argmax(-1).float() - 2) / 2
    return torch.cat([x[:, None], y[:, None], turn, (press & (used > 0)).float()], -1)
