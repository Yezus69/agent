"""The player: eyes that know how far things are, a map in the head of what is out of sight, a mind that picks what to go for, hands on the gamepad.
One net with one set of weights for every game and every body. What a game wants and what its buttons do comes in as words, never as weights.

Places are in the heading frame of yard/sight.py (right, forward where the picture looks, up), from the player's feet, in body heights."""
import math
import os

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
AIM, BEHIND, BACK = STICK + 2 * TURNS + NB, 4, 150  # .., pads one is told of so many moments late, pictures one may still point into
DAY, PAGES = 30, 256  # moments between two entries in the diary, and entries kept: nearly thirteen minutes
MOVE, RIPE, MANY, NEAR = AHEAD // SEG - 1, 300, 128, 256  # stretches in a whole move of the hands; steps of learning before one goes by them; ways of going on they think of at every moment; so many places around are looked at to foresee where a way leads (spread)
DRAWN = 1 + STICK + 2 * TURNS + NB * 2**SEG  # so many throws of the dice go into one stretch of a move
PLAIN, LOOK = 44, 0.3  # so many of the ways it thinks of have one single button in them, or (so many of these) a turn of the view and no button
WAVES = 1  # 2: the best of its ideas are varied and foreseen once more
TRIED, GRAIN, BACKWARD, HOLD = 16, 6, 256, 1800  # so many of its own earlier ways it looks up at every moment; one can begin at every sixth moment; so many of those beginnings are looked through: two and a half minutes
GONE = 10 + 8 * np.arange(192)  # so many moments ago one was at the places that count as places where one has been: two and a half minutes
FEAT, WORDS, LONG, SIGNS = 192, 768, 320, 96  # numbers kept of a place in the map; numbers of a word; words in a booklet at most; words read off the screen at most
ROUND, OFF = 16, 8.0  # so many ways round a thing can lie when one neither sees it nor knows the place; and so many body heights off is the spot one then makes for
SUM = tuple(float(x) for x in os.environ.get("YARD_SUM", "0,0,0,0").split(","))  # besides what a way seems worth as a whole count the parts it is foreseen to have: how much closer one is at its end, and all along it, in body heights; the chance to die; the chance to gain
NOSY = float(os.environ.get("YARD_NOSY", 0))  # how much it is worth to come where one has not been of late, when nothing else speaks for one way or the other
BORED = float(os.environ.get("YARD_BORED", 0))  # how loosely it chooses when nothing has come of anything for three quarters of a minute, as far as it can feel: what seemed right all the time was not
DROP = float(os.environ.get("YARD_DROP", 0.1))  # while learning, so much of what every layer adds is left out by chance: so nothing hangs on any one thing, and no stretch is learned by heart
HELD = float(os.environ.get("YARD_HELD", 0))  # what it picked itself to go for it goes for until it has been there or something else seems surer; so much of its sureness is left from one moment to the next. 0: a new choice at every moment
KEEP = float(os.environ.get("YARD_KEEP", 0))  # how much better another way must seem before one lets go of what one is about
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


def some(x):
    """While learning a part of it is left out by chance"""
    return F.dropout(x, DROP) if DROP and torch.is_grad_enabled() else x


# ---- the net
class Layer(nn.Module):
    """Look round (picture and map), read the booklet, listen to each other, remember, think."""

    def __init__(self, d, h, read):
        super().__init__()
        self.n = nn.ModuleList([Norm(d) for _ in range(5)])
        self.look, self.read, self.talk, self.past, self.mix = Heads(d, h, own=False), Heads(d, h) if read else None, Heads(d, h), Heads(d, h), mlp(d)
        self.recall, self.m = (Heads(d, h), Norm(d)) if read else (None, None)  # looks things up in the diary


class Show(nn.Module):
    """Everything around, laid out once for all layers to look at."""

    def __init__(self, d, h):
        super().__init__()
        self.h, self.kv, self.nk = h, nn.Linear(d, 2 * d, bias=False), Norm(d // h)

    def forward(self, x):
        k, v = (q.unflatten(-1, (self.h, -1)).transpose(-2, -3) for q in self.kv(x).chunk(2, -1))
        return self.nk(k), v


class Ground(nn.Module):
    """What lies where one would come to: every place of the picture and of the map is looked at, the more the nearer it lies to the spot in question, each head with a reach of its own. -> what is there, and how it lies: how far beside, before and below one's feet, and whether anything is known there at all"""

    def __init__(self, d, h):
        super().__init__()
        self.h, self.q, self.kv, self.o = h, nn.Linear(d, d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(d, d, bias=False)
        self.nq, self.nk, self.reach, self.lies = Norm(d // h), Norm(d // h), nn.Parameter(torch.linspace(math.log(0.5), math.log(8), h)), nn.Linear(5 * h, d)
        nn.init.zeros_(self.o.weight), nn.init.zeros_(self.lies.weight), nn.init.zeros_(self.lies.bias)

    def forward(self, x, at, tokens, place, there):
        """x (N,Q,d) asks about the spots at (N,Q,3), in body heights from the feet; tokens (N,S,d) lie at place (N,S,3), there (N,S)"""
        cut = lambda y: y.unflatten(-1, (self.h, -1)).transpose(1, 2)
        k, v = (cut(y) for y in self.kv(tokens).chunk(2, -1))
        q, k = self.nq(cut(self.q(x))), self.nk(k)
        with torch.autocast("cuda", enabled=False):
            at, place, short = at.float(), place.float(), v.dtype
            off = (at.pow(2).sum(-1)[..., None] + place.pow(2).sum(-1)[:, None] - 2 * at @ place.transpose(1, 2)).clamp_min(0)  # (N,Q,S): how far, squared
            near = -off[:, None] / (2 * (2 * self.reach.float()).exp())[:, None, None]
            near = near.masked_fill(~there[:, None, None], -1e4).to(short)  # so many numbers: short ones do
            a = (q.to(short) @ k.to(short).transpose(-1, -2) / math.sqrt(k.shape[-1]) + near).softmax(-1)
            mean = a.float() @ place[:, None] if short == torch.float32 else (a @ place[:, None].to(short)).float()  # (N,h,Q,3)
            lies = torch.cat([ASINH(mean - at[:, None], 0.5), (a * off[:, None].to(short)).sum(-1, keepdim=True, dtype=torch.float32).clamp_min(1e-6).sqrt().log(), torch.logsumexp(near.float(), -1, keepdim=True).clamp_min(-20) / 5], -1)
            lies = self.lies(lies.transpose(1, 2).flatten(-2))
        return self.o((a.to(v.dtype) @ v).transpose(1, 2).flatten(-2)) + lies.to(x.dtype)


def recall(look, first, now, many=TRIED):
    """Which of its own earlier ways to look up: the last ones, those that began nearest to here (rather those with which something happened), and those that began when things looked most alike.
    look(name, ticks (R,K)): what was so at those moments of the life; first, now (R): its first moment known, and this one -> when they began (R,many), which there are, which of them were looked up by likeness"""
    start = now[:, None] - SEG - GRAIN * torch.arange(BACKWARD, device=now.device)
    known, row = start >= first[:, None], torch.arange(len(now), device=now.device)[:, None]
    late = 4
    old = known[:, late:]
    far = (look("way", start[:, late:]) - look("way", now[:, None])).norm(dim=-1)
    felt = look("felt", (start[:, late:, None] + SEG * torch.arange(1, AHEAD // SEG + 1, device=now.device)).flatten(1)).unflatten(1, (-1, AHEAD // SEG))
    much = (felt.float().amax(2) - look("felt", start[:, late:]).float()).clamp_min(0).amax(-1)  # did it gain, was it hurt, did it die then?
    near = (3 * much - far).masked_fill(~old, -1e6)
    a = near.topk((many - late) * 7 // 12, 1).indices
    like = F.normalize(look("state", start[:, late:]).float(), dim=-1) @ F.normalize(look("state", now[:, None]).float(), dim=-1).transpose(1, 2)
    b = like[..., 0].masked_fill(~old, -1e6).scatter(1, a, -1e6).topk(many - late - a.shape[1], 1).indices
    which = torch.cat([torch.arange(late, device=now.device).expand(len(now), -1), a + late, b + late], 1)
    alike = torch.arange(many, device=now.device) >= late + a.shape[1]
    return start[row, which], known[row, which] & (torch.cat([known[:, :late], near.gather(1, a) > -1e5, like[..., 0].masked_fill(~old, -1e6).gather(1, b) > -1e5], 1)), alike.expand(len(now), -1)


@torch.no_grad()
def spread(place, there, many=NEAR):
    """Which of all the places known to look at when one foresees where a way leads. Not those before one's feet: most ways lead far beyond them, and a wall one does not look at is not foreseen. From every direction and every distance some, the farther off the wider apart, above and below too.
    place (N,P,3) from the feet, there (N,P) -> (N,many)"""
    with torch.autocast("cuda", enabled=False):
        x, i = place.float(), torch.arange(place.shape[1], device=place.device)
        flat = x[..., :2].norm(dim=-1)
        ring = (2 * flat.clamp_min(0.5).log2()).floor().clamp(-2, 13).long() + 2  # half an octave wide, from half a body height on
        side, up = (torch.atan2(x[..., 0], x[..., 1]) / (2 * math.pi) * 16).floor().long() % 16, (x[..., 2] > 0.25 * flat + 0.5).long() - (x[..., 2] < -0.25 * flat - 0.5).long() + 1
        cell = ((ring * 16 + side) * 3 + up).masked_fill(~there, 100000)
        order = cell.argsort(dim=1, stable=True)  # in every cell what is in the picture now comes first
        c = cell.gather(1, order)
        first = torch.where(F.pad(c[:, :-1], (1, 0), value=-1) != c, i, 0).cummax(1).values
        rank = torch.zeros_like(c).scatter(1, order, i - first)
        return (rank * 100 + ring).masked_fill(~there, 10**9).topk(min(many, place.shape[1]), largest=False, sorted=False).indices


def nearby(scene):
    """Of everything around (tokens (N,P,d), places (N,P,3), which there are (N,P)) what spread() picks"""
    tokens, place, there = scene[:3]
    i = spread(place, there)
    return tokens.gather(1, i[..., None].expand(-1, -1, tokens.shape[-1])), place.gather(1, i[..., None].expand(-1, -1, 3)), there.gather(1, i)


@torch.no_grad()
def been(spots, gone, there):
    """Has one been there, and when? spots (N,S,3) and gone (N,P,3), where one was GONE moments ago, both from the feet as one looks now; there (N,P): whether one lived then
    -> (N,S,6): how near one came in the last ten seconds, in the last forty and before that; once for what lies close by, once for the whole neighbourhood"""
    with torch.autocast("cuda", enabled=False):
        s, g = spots.float(), gone.float()
        far = (s.pow(2).sum(-1)[..., None] + g.pow(2).sum(-1)[:, None] - 2 * s @ g.transpose(1, 2)).clamp_min(0).masked_fill(~there[:, None], 1e6)
        least = torch.stack([far[..., :12].amin(-1), far[..., 12:49].amin(-1), far[..., 49:].amin(-1)], -1)
        return torch.cat([(-least / (2 * r * r)).exp() for r in (1.5, 4.0)], -1)


def looker(T, at, row=None):
    """Reads a life's trail for recall() and tried(): T as Player.trail has it, one line a life; at(ticks (R,K)): in which columns those moments stand; row (R): whose life"""
    def look(name, s):
        i, c = (torch.arange(len(s), device=s.device) if row is None else row)[:, None], at(s)
        return T[name][i, c // GRAIN if name == "state" else c].float() * (0.01 if name == "pads" else 1)
    return look


def tried(look, first, now, many=TRIED):
    """Its own earlier ways (recall) as the foresight wants them -> pads (R,many,AHEAD,4+NB), places at the beginning of every stretch and at the end, from the feet as one looks now (R,many,L+1,3), how it was turned then against now (R,many), how much it felt gain, hurt and death come with every stretch (R,many,L,3), how long ago (R,many), its state of mind then (R,many,d), which stretches there are (R,many,L), which were looked up by likeness (R,many)
    Those that were looked up by likeness are shown as if they had begun here and now: who fell and woke up elsewhere has lost count of where he is, but he knows the gap when he sees it again."""
    L, dev = AHEAD // SEG, now.device
    start, ok, alike = recall(look, first, now, many)
    at = lambda name, off: look(name, (start[:, :, None] + off).flatten(1)).unflatten(1, (many, -1))
    ends = SEG * torch.arange(L + 1, device=dev)
    there = ok[:, :, None] & (start[:, :, None] + ends[1:] <= now[:, None, None])  # what has not come yet nobody knows
    then, ways = look("yaw", start), at("way", ends)
    yaw = torch.where(alike, then, look("yaw", now[:, None]))
    place = swing((ways - torch.where(alike[..., None], ways[:, :, 0], look("way", now[:, None]))[:, :, None]).flatten(0, 1), yaw.flatten()[:, None]).unflatten(0, (-1, many))
    felt = at("felt", ends)
    tick = torch.arange(AHEAD, device=dev)
    pads = at("pads", tick)
    pads = torch.cat([swing(pads[..., :3], yaw[..., None] - at("yaw", tick))[..., :2], pads[..., 2:]], -1)  # as ways over the ground, against the way one looks now
    return pads, place, then - yaw, (felt[:, :, 1:] - felt[:, :, :-1]).clamp_min(0), (now[:, None] - start).float(), look("state", start), there, alike.float()


class Past(nn.Module):
    """What it did a while ago, near here or when things looked alike, and what came of it: stretch by stretch where that was, what was pressed, how far it got, whether it gained, was hurt or died. So nobody has to fall into the same gap forty times."""

    def __init__(self, d):
        super().__init__()
        self.what, self.where, self.state, self.kind, self.norm = nn.Linear(3 + 3 + 2 + 3 + 1 + 1 + 1, d), nn.Linear(3 * 2 * 4 + 3 + 1, d), nn.Linear(d, d, bias=False), nn.Parameter(torch.zeros(d)), nn.LayerNorm(d)

    def forward(self, deeds, place, turn, came, age, state, there, alike):
        """deeds (N,J,L,d): what was pressed, as WhatIf.part says it; the rest as tried() gives it -> tokens (N,J*L,d), where they lie (N,J*L,3), which there are (N,J*L)"""
        at, went, dead = place[:, :, :-1], place[:, :, 1:] - place[:, :, :-1], F.pad(came[..., 2].cumsum(-1), (1, 0))[..., :-1]
        there = there & (dead < 0.5)
        x = torch.stack([at * 2.0**i for i in (-2, -1, 0, 1)], -1).flatten(-2)
        x = self.where(torch.cat([x.sin(), x.cos(), ASINH(at), at.norm(dim=-1, keepdim=True).clamp_min(0.05).log()], -1).to(deeds.dtype))
        turn, age, alike = (y[:, :, None].expand(*at.shape[:3]) for y in (turn, age, alike))
        x = x + deeds + self.kind + self.state(state.to(deeds.dtype))[:, :, None] + self.what(torch.cat([went, ASINH(went), turn.sin()[..., None], turn.cos()[..., None], came, (age + 1).log()[..., None] / 5, came[..., 2:3].cumsum(2), alike[..., None]], -1).to(deeds.dtype))
        return (self.norm(x.float()).to(deeds.dtype) * there[..., None]).flatten(1, 2), at.flatten(1, 2), there.flatten(1)


class WhatIf(nn.Module):
    """What would come of it? From the state of mind and a way of going on: where one gets to, what is gained, what hurts, and what the state of mind would then be, stretch by stretch.
    First by feeling, and by what came of its own ways before (Past); then it looks at the ground along that way and at how it runs past the places one is after, and thinks again.
    It is learned from ways that were really tried out at one and the same moment, and it is one and the same for all games."""

    def __init__(self, d, h, depth=3, looks=2):
        super().__init__()
        self.ground = nn.ModuleList([nn.ModuleList([Norm(d), Ground(d, h), Norm(d), Heads(d, h), Norm(d), mlp(d)]) for _ in range(looks)])
        self.after = nn.ModuleList([nn.Linear(4 * 5, d) for _ in range(looks)])  # the two places one is told and the two it picked itself (Brain.forward): how the way lies to them
        for m in self.after:
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)
        self.part, self.when = nn.Linear(SEG * d, d), nn.Parameter(torch.randn(AHEAD // SEG, d) * 0.02)
        self.layers = nn.ModuleList([nn.ModuleList([Norm(d), Heads(d, h), Norm(d), Heads(d, h), Norm(d), mlp(d)]) for _ in range(depth)])
        self.end, self.way, self.events, self.worth, self.later = Norm(d), nn.Linear(d, 6), nn.Linear(d, len(EVENTS)), nn.Linear(d, 1), nn.Linear(d, d)
        self.past, self.bare = Past(d), nn.Parameter(torch.zeros(1, d))
        self.gone = nn.ModuleList([nn.Linear(6, d, bias=False) for _ in range(looks)])  # whether the way leads to where one has been already, and when that was (been)
        [nn.init.zeros_(m.weight) for m in self.gone]

    def _all(self, mind, scene, lived):
        """What there is to go by: the state of mind and its own earlier ways, and everything that lies around, those among it -> tokens and which there are; (tokens, places, which there are)"""
        scene = scene[:3] if scene[0].shape[1] <= NEAR else nearby(scene)
        if lived is None:
            return mind, None, scene
        old = self.past(self.part(lived[0].unflatten(2, (AHEAD // SEG, SEG)).flatten(-2)), *lived[1:])
        return torch.cat([mind, old[0].to(mind.dtype)], 1), torch.cat([torch.ones(*mind.shape[:2], dtype=torch.bool, device=mind.device), old[2]], 1)[:, None, None], tuple(torch.cat([x, y.to(x.dtype)], 1) for x, y in zip(scene, old))

    def _look(self, x, step, at, scene, after, past, trail):
        """One look at the ground where the ways x (N*K,L,d) lead: at (N,K*L,3)"""
        (n1, look, n2, talk, n3, mix), lies, gone = step
        (N, S), L = at.shape[:2], x.shape[1]
        off, sure = at[:, :, None] - after[:, None, :, :3].float(), after[:, None, :, 3:].expand(-1, S, -1, -1).float()
        near = lies((torch.cat([ASINH(off, 0.5), off.norm(dim=-1, keepdim=True).clamp_min(0.05).log(), torch.ones_like(sure)], -1) * sure).flatten(-2))
        if trail:
            near = near + gone(been(at, *trail))
        x = x + (look(n1(x).unflatten(0, (N, -1)).flatten(1, 2), at, *scene) + near.to(x.dtype)).unflatten(1, (-1, L)).flatten(0, 1)
        y = n2(x)
        x = x + some(talk(y, talk.keys(y), past))
        return x + some(mix(n3(x)))

    def forward(self, mind, deeds, scene, after, lived=None):
        """mind (N,S,d); deeds (N,K,AHEAD,d): K ways of going on; scene: what is around, (N,P,d), where it lies (N,P,3), which of it there is (N,P), and where one was so far (N,GONE,3), whether one lived then (N,GONE); after (N,4,4): the places one is after and how sure they are; lived: its own earlier ways, as tried() gives them, the pads as Brain.deeds says them
        -> way (N,K,L,6): right, forward, up, how much closer (asinh of body heights), how well one sees then where to next, how far to the right the view has turned; events (N,K,L,4), worth (N,K), later (N,K,L,d)"""
        (N, K), L = deeds.shape[:2], AHEAD // SEG
        trail = scene[3:]
        mind, have, scene = self._all(mind, scene, lived)
        x = (self.part(deeds.unflatten(2, (L, SEG)).flatten(-2)) + self.when).flatten(0, 1)
        past = torch.ones(L, L, dtype=torch.bool, device=x.device).tril()
        for n1, talk, n2, look, n3, mix in self.layers:
            y = n1(x)
            x = x + talk(y, talk.keys(y), past)
            x = x + some(look(n2(x).unflatten(0, (N, K)).flatten(1, 2), look.keys(mind), have).unflatten(1, (K, L)).flatten(0, 1))
            x = x + some(mix(n3(x)))
        first = self.way(self.end(x)).unflatten(0, (N, K))
        for step in zip(self.ground, self.after, self.gone):
            x = self._look(x, step, SINH(self.way(self.end(x))[..., :3].float()).detach().unflatten(0, (N, K)).flatten(1, 2), scene, after, past, trail)  # so far it thinks it would come here
        x = self.end(x).unflatten(0, (N, K))
        return dict(way=self.way(x), events=self.events(x), worth=self.worth(x.mean(-2))[..., 0], later=self.later(x), first=first)

    def places(self, mind, at, scene, after, lived=None):
        """Whoever came along here, whatever was pressed: at (N,K,L,3) -> how much closer one is there (N,K,L), what happens (N,K,L,4). Learned from all that was tried, the teacher's ways too, for a place gives nothing away: so it knows the lie of the land, on which the foresight looks with the same eyes"""
        trail = scene[3:]
        (N, K, L), (mind, _, scene) = at.shape[:3], self._all(mind, scene, lived)
        x, past = (self.bare + self.when).to(mind.dtype).expand(N * K, L, -1), torch.ones(L, L, dtype=torch.bool, device=at.device).tril()
        for step in zip(self.ground, self.after, self.gone):
            x = self._look(x, step, at.flatten(1, 2).float(), scene, after, past, trail)
        x = self.end(x).unflatten(0, (N, K))
        return self.way(x)[..., 3], self.events(x)


class Moves(nn.Module):
    """Whole ways of going on, as the hands would like them: laid down stretch by stretch, each knowing those before it. Learned from the ways that turned out well where many were really tried at one and the same moment.
    So a press has its moment and a turn its shape, two good ways stay two and are never mixed into a bad one, and no rule beside it says when to press.
    Shown a place they lay down the way there, asked for a button they press it: that they learn from the same tries, for one of them comes nearest to any place one could name, and in some of them that button went down."""

    def __init__(self, d, h, depth=3):
        super().__init__()
        self.begin, self.put, self.when = nn.Parameter(torch.randn(d) * 0.02), nn.Linear(SEG * d, d), nn.Parameter(torch.randn(MOVE, d) * 0.02)
        self.layers = nn.ModuleList([nn.ModuleList([Norm(d), Heads(d, h), Norm(d), Heads(d, h), Norm(d), mlp(d)]) for _ in range(depth)])
        self.end, self.stick, self.view = Norm(d), nn.Linear(d, STICK), nn.Linear(d, 2 * TURNS)
        self.now, self.knob, self.press = nn.Linear(d, 256), nn.Linear(d, 256), nn.Linear(256, 2**SEG)  # what is wanted now, what this button is good for, in which of its moments it is down
        for m in (self.stick, self.view, self.press):
            nn.init.normal_(m.weight, std=0.01), nn.init.zeros_(m.bias)
        with torch.no_grad():
            self.press.bias[0] = 2.0
        self.see = nn.ModuleList([nn.ModuleList([Norm(d), Heads(d, h)]) for _ in range(depth)])  # and they look at what lies around, not only at what the mind makes of it: nobody finds the way round a wall by hearsay
        self.goto, self.wish, self.asked = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False), nn.Parameter(torch.zeros(256))
        nn.init.zeros_(self.goto.weight), nn.init.zeros_(self.wish.weight)
        self.register_buffer("ripe", torch.zeros(()))  # how many steps it has learned: before some hundreds nobody goes by it
        self.register_buffer("led", torch.zeros(()))  # and how many to go where it is shown

    def forward(self, mind, deeds, to=None, want=None, does=None, around=None):
        """around: nearby(): what lies around, tokens (N,P,d), places, which there are (N,P); mind (N,S,d), deeds (N,K,k*SEG,d): the stretches laid down so far, k of them; to (N,K,d): the place to go to, as Brain.places says it; want (N,K,NB): the buttons asked for, does (N,K,d): what those do -> for these and the next one: stick (N,K,k+1,STICK), view (..,2,TURNS), press (..,NB,2**SEG) as logits"""
        (N, K), k = deeds.shape[:2], deeds.shape[2] // SEG
        x = torch.cat([self.begin.to(deeds.dtype).expand(N, K, 1, -1), self.put(deeds.unflatten(2, (k, SEG)).flatten(-2))], 2)[:, :, :MOVE]
        k = x.shape[2]
        x = (x + self.when[:k].to(x.dtype) + (0 if to is None else self.goto(to)[:, :, None]) + (0 if want is None else self.wish(does)[:, :, None])).flatten(0, 1)
        past = torch.ones(k, k, dtype=torch.bool, device=x.device).tril()
        for (n1, talk, n2, look, n3, mix), (n4, see) in zip(self.layers, self.see):
            y = n1(x)
            x = x + talk(y, talk.keys(y), past)
            x = x + some(look(n2(x).unflatten(0, (N, K)).flatten(1, 2), look.keys(mind)).unflatten(1, (K, k)).flatten(0, 1))
            if around is not None:
                x = x + some(see(n4(x).unflatten(0, (N, K)).flatten(1, 2), see.keys(around[0].to(x.dtype)), around[2][:, None, None]).unflatten(1, (K, k)).flatten(0, 1))
            x = x + some(mix(n3(x)))
        return self.says(self.end(x).unflatten(0, (N, K)), mind, want)

    def draw(self, mind, goto, wish, want, used, deeds, chance, around):
        """For playing: whole moves drawn by their chances, stretch by stretch, each knowing those before it -> pads (n,K,MOVE*SEG,4+NB).
        mind (n,S,d); goto, wish (n,K,d), want (n,K,NB): the place each is to go to and the button it is asked for, nought for those nobody told anything; used (n,NB); deeds: what pads do, in the brain's words; chance (n,K,MOVE,DRAWN): numbers between 0 and 1"""
        n, K = chance.shape[:2]
        lot = -(-chance.clamp(1e-7, 1 - 1e-7).log()).log()  # with this added the likeliest is one drawn by its chances
        mask = around[2][:, None, None]
        around, ground, kept, out, x = [look.keys(mind) for _, _, _, look, _, _ in self.layers], [see.keys(around[0].to(mind.dtype)) for _, see in self.see], [[] for _ in self.layers], [], self.begin.to(mind.dtype).expand(n, K, -1)
        for k in range(MOVE):
            x = (x + self.when[k].to(x.dtype) + goto + wish).flatten(0, 1)[:, None]
            for (n1, talk, n2, look, n3, mix), (n4, see), there, lies, old in zip(self.layers, self.see, around, ground, kept):
                y = n1(x)
                old.append(talk.keys(y))
                x = x + talk(y, [torch.cat(q, 2) for q in zip(*old)])
                x = x + look(n2(x)[:, 0].unflatten(0, (n, K)), there).flatten(0, 1)[:, None]
                x = x + see(n4(x)[:, 0].unflatten(0, (n, K)), lies, mask).flatten(0, 1)[:, None]
                x = x + mix(n3(x))
            says = {q: y[:, :, 0].float() for q, y in self.says(self.end(x).unflatten(0, (n, K)), mind, want).items()}
            u, a, b, c = lot[:, :, k].split([1, STICK, 2 * TURNS, NB * 2**SEG], -1)
            i, turn, when = (says["stick"] + a).argmax(-1), (says["view"] * 1.5 + b.unflatten(-1, (2, TURNS))).argmax(-1), (says["press"] + c.unflatten(-1, (NB, 2**SEG))).argmax(-1)
            a, r = (((i - 1).clamp_min(0) // PUSH) + chance[:, :, k, 0] - 0.5) * 2 * math.pi / WAYS, torch.where(i == 0, 0.0, torch.where((i - 1) % PUSH == 1, 1.0, 0.55))
            down = (when[:, :, None] >> torch.arange(SEG, device=x.device)[:, None]) & 1
            out.append(torch.cat([torch.cat([torch.stack([r * a.sin(), r * a.cos()], -1), (turn.float() - 2) / 2], -1)[:, :, None].expand(-1, -1, SEG, -1), down * (used[:, None, None] > 0)], -1))
            x = self.put(deeds(out[-1]).flatten(-2))
        return torch.cat(out, 2)

    def says(self, x, mind, want):
        knob = self.knob(mind[:, -NB:])[:, None, None] + (0 if want is None else want[:, :, None, :, None] * 10 * self.asked)  # ten times: so few numbers have to learn so much
        return dict(stick=self.stick(x), view=self.view(x).unflatten(-1, (2, TURNS)), press=self.press(F.gelu(self.now(x)[..., None, :] + knob)))


def moments(pads):
    """Which of a stretch's moments every button is down in, as one number: pads (..., k*SEG, 4+NB) -> (..., k, NB)"""
    on = (pads[..., 4:] > 0.5).long().unflatten(-2, (-1, SEG))
    return (on * (2 ** torch.arange(SEG, device=pads.device))[:, None]).sum(-2)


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
        self.end, self.what_if, self.moves = Norm(d), WhatIf(d, h), Moves(d, h)
        self.stick, self.view = nn.Linear(d, STICK), nn.Linear(d, 2 * TURNS)
        self.button, self.fore, self.felt = nn.Linear(d, 1), nn.Linear(d, len(FORE)), nn.Linear(d, len(FELT))
        self.ask, self.key, self.none, self.keen = nn.Linear(d, 2 * 128), nn.Linear(d, 128, bias=False), nn.Linear(d, 2), nn.Parameter(torch.tensor(2.0))
        self.call, self.heed, self.heard, self.strict = nn.Linear(d, 128, bias=False), nn.Linear(d, 2 * 128), nn.Parameter(torch.zeros(2)), nn.Parameter(torch.tensor(2.0))  # what a word would look like, as a place's key says it; which of the words on the screen to look for
        nn.init.normal_(self.heed.weight, std=0.02)
        self.round = nn.Linear(d, 2 * ROUND)  # which way it must be, when it is nowhere in sight nor in mind
        for m in (self.stick, self.view, self.button, self.fore, self.felt, self.none, self.round):
            nn.init.normal_(m.weight, std=0.01), nn.init.zeros_(m.bias)
        self.own = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])  # and the places it pointed at itself a moment ago, as far as it was sure of them: so its hands go where its mind looks
        self.entry, self.face, self.clock, self.blank = nn.Linear(2 * d, d), nn.Linear(2, d), nn.Linear(24, d), nn.Parameter(torch.randn(d) * 0.02)  # the diary: what one was after and how it went, where one stood, which way one looked, when
        self.stand = nn.Linear(d, d, bias=False)  # and the same three of this moment
        self.hint, self.deed_now = nn.Linear(WORDS, d, bias=False), nn.Linear(WORDS, d, bias=False)  # what the screen says that a button does right now
        self.visited = nn.Linear(6, d, bias=False)  # whether one has been at a place, and when (been)
        self.does = nn.Linear(128, 3)  # what a place's key says of the thing there: it does one good, it hurts, it can be used
        [nn.init.zeros_(m.weight) for m in (*self.given, *self.own, self.stand, self.visited, self.hint, self.deed_now)]

    def take(self, weights):
        """Weights of a brain that may have had fewer parts: what it did not have begins as it is made above, mostly without a say."""
        mine, grown = self.state_dict(), []
        weights = {k: v.float() if v.is_floating_point() else v for k, v in weights.items()}
        for k, v in weights.items():
            if k in mine and v.shape != mine[k].shape and v.shape[1:] == mine[k].shape[1:]:  # it says more than it did then
                weights[k] = torch.cat([v.to(mine[k].device), 0 * mine[k][len(v) :]])
                grown.append(k)
        lacks = self.load_state_dict(weights, strict=False)
        assert not lacks.unexpected_keys, lacks.unexpected_keys
        return lacks.missing_keys + grown

    def stands(self, at, t):
        """Where one stands or stood in this life and which way one looked (..., 5), and at which of its moments (...)"""
        a = t[..., None].float() / (10 * 2 ** torch.arange(12, device=t.device)) * math.pi
        return self.places(at[..., :3]) + self.face(at[..., 3:]) + self.clock(torch.cat([a.sin(), a.cos()], -1))

    def places(self, p):
        far = p.norm(dim=-1, keepdim=True).clamp_min(1e-3)
        return self.where(torch.cat([ASINH(p), p / far, far.log(), wave(torch.stack([torch.atan2(p[..., 0], p[..., 1]) / math.pi, p[..., 2] / far[..., 0], ASINH(p[..., 2], 1.0) / 3], -1), 6)], -1).float())

    def deeds(self, pads, means, used, now=None):
        """What is pressed, said by what it does and not by which button it is: pads (n,...,4+NB), means (n,NB,WORDS), used (n,NB), now (n,NB,WORDS): what the screen says that they do at this moment"""
        does = self.deed(means) if now is None else self.deed(means) + self.deed_now(now)
        return self.push(pads[..., :4]) + torch.einsum("n...b,nbd->n...d", pads[..., 4:], does * used[..., None])

    def scene(self, z, ctx, place, seen, spot, age, there, said=None, sign_at=None, sign_there=None, visited=None):
        """One list of everything around: the picture's patches now, the map, the words that stand on the screen. z (m,P,c) ctx (m,P,e) place (m,P,3); seen (m,M,FEAT) spot (m,M,3) age (m,M) there (m,M) whether that place of the map is filled;
        said (m,SIGNS,d): what words() makes of the words read, sign_at (m,SIGNS,4): middle, width and height of a word's line on the screen, sign_there (m,SIGNS); visited (m,P+M,6): been() for the places of the picture and of the map"""
        m, dev = len(z), z.device
        visited = torch.zeros(m, z.shape[1] + seen.shape[1], 6, device=dev) if visited is None else visited
        if said is None:
            said, sign_at, sign_there = torch.zeros(m, SIGNS, self.d, device=dev), torch.zeros(m, SIGNS, 4, device=dev), torch.zeros(m, SIGNS, dtype=torch.bool, device=dev)
        said = (said + self.sign(wave(sign_at, 6)).to(said.dtype) + self.written.to(said.dtype)) * sign_there[..., None]
        return torch.cat([again(self._now, z, ctx, place, visited[:, : z.shape[1]]), again(self._map, seen, spot, age, there, visited[:, z.shape[1] :]), said.to(ctx.dtype)], 1), torch.cat([torch.ones(*z.shape[:2], dtype=torch.bool, device=dev), there, sign_there], 1)

    def _now(self, z, ctx, place, visited):
        x = self.what(z) + self.feel(ctx) + self.places(place).to(ctx.dtype) + self.kind[0].to(ctx.dtype) + self.visited(visited).to(ctx.dtype)
        for n1, talk, n2, mix in self.near:
            y = n1(x)
            x = x + talk(y, talk.keys(y))
            x = x + mix(n2(x))
        return x

    def _map(self, seen, spot, age, there, visited):
        x, age = self.seen(seen), age.masked_fill(~there, 0).float()
        return (x + self.places(spot).to(x.dtype) + self.old(torch.stack([torch.log1p(age) / 5, torch.exp(-age / 10)], -1)).to(x.dtype) + self.kind[1].to(x.dtype) + self.visited(visited).to(x.dtype)) * there[..., None]

    def forward(self, scene, there, body, pads, down, given, words, read, means, used, tq, tk, mask, take=None, now=None, diary=None, hints=None):
        """scene (n*T, L, d), there (n*T, L); body (n,T,REG*e+8), pads (n,T,4+NB) pressed some moments ago; down (n,T,NB,2): the buttons that are down now, and were a moment before; given (n,T,4,4): two places one is told and two it picked itself, as everywhere from the feet in body heights, and how sure that is; words (n,W,WORDS), read (n,W) which are words; means (n,NB,WORDS), used (n,NB); tq, tk, mask: time, as in yard/sight.py;
        now: where one stands and which way one looks (n,T,5), the moment of this life (n,T); diary: the entries (n,E,2,d), their stands (n,E,5), their moments (n,E), which there are (n,E)"""
        n, T = body.shape[:2]
        k = torch.cat([torch.zeros(self.free + 4, self.d, device=body.device)[None].expand(n, -1, -1), self.means(means) * used[..., None]], 1)
        told = sum(f(self.places(given[..., i, :3]).to(body.dtype)) * given[..., i, 3:] for i, f in enumerate((*self.given, *self.own)))
        x = (self.slot + k)[:, None] + (self.body(body) + self.deeds(pads, means, used) + told)[:, :, None]
        x = torch.cat([x[..., : self.free + 4, :], x[..., self.free + 4 :, :] + down.to(x.dtype) @ self.down.to(x.dtype) + (0 if hints is None else hints.to(x.dtype))], -2)  # hints (n,T,NB,d): hint() of what the screen says that each button does now
        x = x + self.stand(self.stands(*now).to(body.dtype))[:, :, None]
        mine = torch.cat([self.blank.to(body.dtype).expand(n, 1, -1), self.entry(diary[0].flatten(-2).to(body.dtype)) + self.stands(diary[1], diary[2]).to(body.dtype)], 1)
        old = torch.cat([torch.ones(n, T, 1, dtype=torch.bool, device=x.device), (diary[2][:, None] < now[1][..., None]) & diary[3][:, None]], 2).repeat_interleave(x.shape[2], 1)[:, None]
        words, around = self.words(words), again(self.show, scene)
        hush = read[:, None, None, None, :] if read is not None else None
        for i, b in enumerate(self.layers):
            x = x + some(b.look(b.n[0](x).flatten(0, 1), around, there[:, None, None, :]).unflatten(0, (n, T)))
            if b.read is not None:
                q = b.n[1](x).flatten(1, 2)
                x = x + some(b.read(q, b.read.keys(words), hush[:, 0]).unflatten(1, (T, -1)))
                x = x + some(b.recall(b.m(x).flatten(1, 2), b.recall.keys(mine), old).unflatten(1, (T, -1)))
            y = b.n[2](x).flatten(0, 1)
            x = x + some(b.talk(y, b.talk.keys(y)).unflatten(0, (n, T)))
            y = b.n[3](x).transpose(1, 2)
            key, val = b.past.keys(y)
            key = spin(key, tk)
            if take is not None:
                key, val = take(i, key, val)
            x = x + some(b.past(y, (key, val), mask, tq).transpose(1, 2))
            x = x + some(b.mix(b.n[4](x)))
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
            return dict(stick=self.stick(x[..., f, :]), view=self.view(x[..., f + 1, :]).unflatten(-1, (2, TURNS)), button=self.button(x[..., f + 4 :, :])[..., 0], fore=self.fore(x[..., f + 3, :]), felt=self.felt(x[..., f + 3, :]), point=point, round=self.round(x[..., f + 2, :]).unflatten(-1, (2, ROUND)), mind=mind, key=key[:, :, :PATCHES])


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
            j = torch.arange(line.shape[1], device=self.dev).expand_as(line)
            last = torch.full_like(self.row, -1).scatter_reduce_(1, line, torch.where(far < 60, j, -1), "amax")  # one line, one patch: when several want the same, one of them gets all of it
            new, k = last >= 0, last.clamp_min(0)
            put = lambda x, y: x.copy_(torch.where(new.unsqueeze(-1) if x.ndim > 2 else new, y.gather(1, k[..., None].expand(-1, -1, x.shape[-1]) if x.ndim > 2 else k), x))
            put(self.feat, feat), put(self.spot, spot), put(self.row, row), self.when.masked_fill_(new, t), self.there.logical_or_(new)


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
        self.mind, self.draw, self.what_if = self._mind, lambda *a: brain.moves.draw(*a[:4], a[6], lambda pads: brain.deeds(pads, *a[5:7]), a[4], a[7:]), brain.what_if
        if fast:
            for part, which in ((brain, lambda k: k not in ("ask", "heed", "call", "none", "stick", "view", "button", "fore", "felt", "round", "does") and not k.endswith(".lies")), (self.eyes.core, lambda k: k.split(".")[0] in ("inp", "pos", "near", "match", "pad", "own"))):
                [m.to(torch.bfloat16) for k, m in part.named_modules() if isinstance(m, nn.Linear) and which(k)]  # else each of them is made half as fine again at every single use
            [torch._dynamo.mark_static_address(x) for ring in self.rings for x in ring]
            self.mind, self.draw, self.what_if = (torch.compile(x, mode="reduce-overhead", dynamic=False) for x in (self.mind, self.draw, self.what_if))
        self.ripe, self.led = float(brain.moves.ripe), float(brain.moves.led)  # how much the hands have learned; kept here, for to ask the card means to wait for it
        self.ages = torch.as_tensor(GONE, device=self.dev)
        self.longs, self.onward = torch.tensor([1, 2, 6, AHEAD], device=self.dev), torch.tensor([0.0, 1.0], device=self.dev)
        self.looks, self.whiles = torch.tensor([[-1, 0], [1, 0], [-1, 0], [1, 0], [-0.5, 0], [0.5, 0], [0, 1], [0, -1]], device=self.dev).float(), torch.tensor([2, 4, 7, 12, AHEAD], device=self.dev)  # ways to turn the view, and for how long
        self.birth, self.t, self.fresh = f(n, t=torch.long), -1, torch.ones(n, dtype=torch.bool, device=self.dev)
        self.words, self.read, self.means, self.used = f(n, LONG, WORDS), f(n, LONG, t=torch.bool), f(n, NB, WORDS), f(n, NB)
        self.sign, self.sign_at, self.sign_there = f(n, SIGNS, WORDS), f(n, SIGNS, 4), f(n, SIGNS, t=torch.bool)
        self.given, self.hints = f(n, 2, 4), f(n, NB, WORDS)
        self.pads, self.before, self.told, self.rows = f(n, 4 + NB), f(n, 4 + NB), f(BEHIND, n, 4 + NB), f(n, t=torch.long)  # what was decided last, and before: that one was pressed while the newest picture came about; what the brain is told of it, only some moments later: else it would learn to go on with whatever it did last
        self.pick = torch.Generator(device=self.dev).manual_seed(0)
        self.dull = torch.zeros(n, device=self.dev)
        self.sway, self.swung, self.faced, self.soon = f(n, 5), f(n), f(n), f(n)  # what a push of the right stick does to the view, felt out anew in every life; how far it turned just now, which way it looked, and how far it will have turned when what is decided now is pressed
        self.plan, self.fresh_plan = None, torch.ones(n, dtype=torch.bool, device=self.dev)
        self.wanted, self.wants = f(n, 2, 3), f(n, 2)  # places somebody who watches wants it to go to, in the life's frame, and whether there are any
        self.shown, self.near = f(n, 2, t=torch.long), f(n, 2)  # the picture they were shown in, and how near counts as being there: the farther off it was, the less exactly one feels where it is by the time one comes there
        self.picked, self.sure = f(n, 2, 3), f(n, 2)  # the places its own mind pointed at a moment ago, in the life's frame, and how sure it was
        self.meant, self.means_it = f(n, 2, 3), f(n, 2)  # those of them it keeps to (HELD), and how much it still means it
        self.diary = f(n, PAGES, 2, d, t=torch.bfloat16), f(n, PAGES, 5), f(n, PAGES, t=torch.long), f(n, PAGES, t=torch.bool)
        self.lately = f(BACK, n, PATCHES, 3, t=torch.float16), f(BACK, n, 3), f(BACK, n)  # what the last pictures showed where: one may point into them for some time yet
        self.urge, self.fresh_urge, self.patience = f(n, NB), torch.ones(n, dtype=torch.bool, device=self.dev), 0.98
        self.dark, self.cut = f(n, t=torch.long), f(n, t=torch.long)  # for how many pictures there has been nothing to see; since when all is new: behind a door, a painting, a fall the old places are not where they were
        self.quiet = f(n, t=torch.bool)  # whether it presses no button of its own accord, because somebody asked for that
        self.wished, self.wish_there, self.wish_t = f(n, NB), f(n, t=torch.bool), f(n, t=torch.long)  # a button somebody asks for; whether only when one is there; since when
        self.obeys = 1.0  # how strictly the hands go where they are pointed: 0 as they see fit, 1 as one who was shown the place
        self.felt_so = f(BEHIND, n, REG * brain.cfg["e"])  # how the body felt to the eyes in the last moments
        self.trail = dict(way=f(n, HOLD, 3), yaw=f(n, HOLD), pads=f(n, HOLD, 4 + NB, t=torch.int8), felt=f(n, HOLD, 3, t=torch.float16), state=f(n, HOLD // GRAIN, d, t=torch.bfloat16))  # its life so far, moment by moment: where it was, what it pressed, what it felt come of it, its state of mind

    def take(self, path):
        """What was learned: the brain's weights, and those of the eyes if they went on learning; path: the file, or what was read from it. -> how many steps it has learned"""
        ck = path if isinstance(path, dict) else torch.load(path, map_location="cpu", weights_only=False)
        self.brain.take(ck["brain"])
        if "core" in ck:
            self.eyes.core.load_state_dict(ck["core"])
        self.ripe, self.led = float(self.brain.moves.ripe), float(self.brain.moves.led)
        return ck.get("step", 0)

    def begin(self, i, words, read, means, used):
        """A new life for body i: its booklet and what its buttons do, in numbers (yard/words.py)."""
        self.fresh[i], self.sign_there[i] = True, False
        self.eyes.forget(i)
        self.words[i], self.read[i], self.means[i], self.used[i] = (torch.as_tensor(x, device=self.dev, dtype=a.dtype) for x, a in ((words, self.words), (read, self.read), (means, self.means), (used, self.used)))
        self.pads[i], self.before[i], self.told[:, i], self.rows[i], self.given[i], self.wants[i], self.sure[i], self.fresh_plan[i], self.fresh_urge[i], self.wished[i] = 0, 0, 0, 0, 0, 0, 0, True, True, 0
        self.quiet[i], self.dull[i], self.hints[i], self.means_it[i] = False, 0, 0, 0

    def signs(self, i, page):
        """What stands on body i's screen (yard/reader.py): stays until the next page"""
        k, now = len(page["at"]), page.get("hints") or {}
        self.hints[i] = 0
        if now:
            which = torch.tensor(list(now), device=self.dev)
            self.hints[i, which] = torch.from_numpy(np.stack(list(now.values()))).to(self.dev, non_blocking=True).float()
            self.used[i, which] = 1  # what the screen names can be pressed, whether the booklet knows of it or not
        self.sign_there[i] = torch.arange(SIGNS, device=self.dev) < k
        self.sign[i, :k], self.sign_at[i, :k] = (torch.from_numpy(page[q]).to(self.dev, non_blocking=True).float() for q in ("vec", "at"))

    # ---- somebody who only watches says where to go: a strong mind that needs seconds for a thought, or the teacher in its place
    def _then(self, i, t):
        """Whether body i still knows the picture of tick t, and if so what it felt then: where all its patches lay, where it stood, which way it looked"""
        return [x[t % BACK, i] for x in self.lately] if max(self.t - BACK + 1, int(self.birth[i]), int(self.cut[i])) <= t <= self.t else None

    @torch.inference_mode()
    def place_of(self, i, at, t):
        """Where that lies in the frame of the life which the picture of tick t shows at `at`, shares (right, down) of it: its own eyes say how far off. However old the picture is by now: the place stays where it was. None: it is forgotten"""
        if then := self._then(i, t):
            place, way, yaw = then
            return way + swing(place[min(14, max(0, int(at[1] * 15))) * 20 + min(19, max(0, int(at[0] * 20)))].float()[None], -yaw[None])[0]

    @torch.inference_mode()
    def place_off(self, i, right, far, t, start=None):
        """The place so many radians to the right of where the picture of tick t looked (pi: behind) and so many body heights away; start: from there on, else from where the body stood then"""
        if then := self._then(i, t):
            _, way, yaw = then
            return (way if start is None else start) + swing(torch.tensor([[far * math.sin(right), far * math.cos(right), 0.0]], device=self.dev), -yaw[None])[0]

    @torch.inference_mode()
    def lead(self, i, k, to, t=None):
        """Body i shall go for this place: k 0 what it is after in the end, 1 where to next. t: when it was shown. None: nowhere any more"""
        if to is None:
            self.wants[i, k] = 0
        else:
            self.wanted[i, k], self.wants[i, k], self.shown[i, k], self.near[i, k] = to, 1, self.t if t is None else t, (0.2 * (to - self.lately[1][self.t % BACK, i])[:2].norm()).clamp_min(1)
        return to is not None

    def order(self, i, k, at=None, t=None):
        """Go for the spot at `at` in the picture of tick t (self.t: the newest). -> whether that picture is still known"""
        return self.lead(i, k, None) or True if at is None else self.lead(i, k, self.place_of(i, at, self.t if t is None else t), t) if self._then(i, self.t if t is None else t) else False

    def order_way(self, i, k, right, far, t=None):
        """The same for what is not in the picture"""
        t = self.t if t is None else t
        return self.lead(i, k, self.place_off(i, right, far, t), t) if self._then(i, t) else False

    def ordered(self, i, k):
        """Where that place is by now, by its own feeling of how it moved: (right, forward, up) from its feet in body heights; None when there is none"""
        return self.heeds[i, k, :3].tolist() if self.wants[i, k] > 0 else None

    @torch.inference_mode()
    def look(self, rgb):
        """-> what the brain gets of this moment; kept for the learner"""
        E, C, t = self.eyes, self.eyes.core, self.t + 1
        p = self.before
        z = E.see(torch.as_tensor(rgb).to(self.dev), torch.stack([p[:, 0], p[:, 1], p[:, 4], p[:, 5], p[:, 10]], 1))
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

    def _mind(self, z, ctx, place, feat, spot, age, there, body, told, down, given, when, mask, at, stand, life, gone, then, hints, *diary):
        """One tick of the brain: `at` is the place in the rings where this tick is remembered."""

        def take(i, k, v):
            a, b = self.rings[i]
            return a.index_copy_(3, at, k), b.index_copy_(3, at, v)

        scene, there = self.brain.scene(z, ctx, place, feat.float() / 40, spot, age, there, self.brain.words(self.sign), self.sign_at, self.sign_there, been(torch.cat([place, spot], 1), gone, then))
        return dict(self.brain(scene, there, body[:, None], told[:, None], down[:, None], given[:, None], self.words, self.read, self.means, self.used, when, when, mask, take, (stand[:, None], life[:, None]), diary, self.brain.hint(hints)[:, None]), scene=scene[:, None, :-SIGNS])

    def _swaying(self, yaw):
        """How far the view will turn (to the left) until what is decided now is pressed, a tenth of a second from now. Thumbs aim at the picture there will be then: who aims at the one he sees runs beside the way he chose whenever the view turns"""
        first = self.t == self.birth
        turned = torch.where(first, 0.0, torch.remainder(yaw - self.faced + math.pi, 2 * math.pi) - math.pi)
        x, was = self.before[:, 2], self.swung
        W = 0.99 * self.sway * ~first[:, None] + torch.stack([x * x, x * was, was * was, x * turned, was * turned], -1) * ~first[:, None]
        a, b, c, p, q = W.unbind(-1)
        a, c = a + 0.05, c + 0.05
        self.sway, self.swung, self.faced = W, turned, yaw.clone()
        self.soon = (((c * p - b * q) * self.pads[:, 2] + (a * q - b * p) * turned) / (a * c - b * b)).clamp(-1, 1)

    @torch.inference_mode()
    def act(self, rgb):
        """The next picture -> chances over the gamepad's choices, and what was thought"""
        self.map.forget(self.fresh)
        self.diary[3][self.fresh] = False
        self.birth = torch.where(self.fresh, self.t + 1, self.birth)
        self.fresh[:] = False
        o = self.look(rgb)
        self.t += 1
        t = self.t
        self._swaying(o["yaw"].float())
        self.dark[:] = torch.where(torch.as_tensor(rgb).to(self.dev).float().flatten(1).std(1) < 6, self.dark + 1, 0)
        new = self.dark >= 3
        self.wants[new], self.wished[new], self.quiet[new], self.cut[new], self.means_it[new] = 0, 0, False, t + 1, 0
        for x, y in zip(self.lately, (o["place"], o["way"], o["yaw"])):
            x[t % BACK] = y
        here = lambda x: swing(x - o["way"][:, None], o["yaw"][:, None])
        to = here(self.wanted)
        told = torch.where(self.wants[..., None] > 0, torch.cat([to, (self.wants / (1 + (t - self.shown) / 50))[..., None]], -1), self.given)  # the older an order, the less sure one is of the place
        if HELD:  # nobody says anything: it keeps to what it chose until it has been there or something else seems surer
            off = here(self.meant)
            self.means_it *= HELD * ((off[..., :2].norm(dim=-1) > 1.2) | (off[..., 2].abs() > 2))
            surer = self.sure >= self.means_it
            self.meant[:], self.means_it[:] = torch.where(surer[..., None], self.picked, self.meant), torch.where(surer, self.sure, self.means_it)
            told = torch.where(told[..., 3:] > 0, told, torch.cat([here(self.meant), self.means_it[..., None]], -1))
        self.heeds = filled(torch.cat([told, torch.cat([here(self.picked), self.sure[..., None]], -1)], 1))
        self.wants[:, 1] *= (to[:, 1, :2].norm(dim=-1) > self.near[:, 1]) | (to[:, 1, 2].abs() > 2)  # an order to go somewhere is done when one has been there; from then on one goes on as one sees fit
        with torch.autocast("cuda", torch.bfloat16):
            M = self.map
            there = M.there.clone()
            spot = swing(M.spot - o["way"][:, None], o["yaw"][:, None])
            at = t % self.span
            ticks = t - (at - torch.arange(self.span, device=self.dev)) % self.span
            when = torch.full((1,), t, device=self.dev)
            stand, life = torch.cat([o["way"], o["yaw"][:, None].sin(), o["yaw"][:, None].cos()], -1), t - self.birth
            was = life[:, None] - self.ages
            gone = swing(self.trail["way"][torch.arange(self.n, device=self.dev)[:, None], was.clamp_min(0) % HOLD] - o["way"][:, None], o["yaw"][:, None]), was >= 0  # where it was so far in this life
            out = self.mind(o["z"], o["ctx"], o["place"], M.feat, spot, t - M.when, M.there, o["body"], self.told[0], torch.stack([self.pads[:, 4:], self.before[:, 4:]], -1), self.heeds, when, (ticks[None] >= self.birth[:, None])[:, None, None, None], when % self.span, stand, life, *gone, self.hints, *self.diary)
            out = {k: v.clone() if self.fast else v for k, v in out.items()}  # what was compiled writes over it the next time
        writes = life % DAY == DAY - 1  # an entry in the diary: what it is after, and how it goes
        entry, page = out["mind"][:, 0, self.brain.free + 2 : self.brain.free + 4].float(), life // DAY % PAGES
        i = torch.arange(self.n, device=self.dev)
        for x, y in zip(self.diary, (entry.to(torch.bfloat16), stand, life, writes)):
            x[i, page] = torch.where(writes.view(-1, *[1] * (y.ndim - 1)), y, x[i, page])
        point = out["point"][:, 0].float()
        likely, all_ = point[..., :-1].softmax(-1), torch.cat([o["place"], spot], 1).float()
        best = all_.gather(1, likely.argmax(-1)[..., None].expand(-1, -1, 3))
        near = likely * (torch.cdist(best, all_) < 1 + 0.1 * best.norm(dim=-1, keepdim=True))  # a place is shown by many patches: how sure it is of all of them together, and their middle
        at_ = (near @ all_) / near.sum(-1, keepdim=True)
        sure, (way_, clear) = (-point[..., -1]).sigmoid() * near.sum(-1), bearing(out["round"][:, 0])
        clear = ((clear - 3 / ROUND) / (1 - 3 / ROUND)).clamp_min(0) * point[..., -1].sigmoid()  # and when it is nowhere to be seen: that way it must be, as far as that is more than a guess
        at_ = torch.where((clear > sure)[..., None], OFF * torch.stack([way_.sin(), way_.cos(), 0 * way_], -1), at_)
        self.picked[:], self.sure[:] = o["way"][:, None] + swing(at_, -o["yaw"][:, None]), torch.maximum(sure, clear)
        self.memo = dict(o, map=torch.where(M.there, M.row, -1), age=t - self.birth, writes=writes, entry=entry, stand=stand)  # the map as it was used, as lines of the life's list
        row = self.rows[:, None] + torch.arange(self.new, device=self.dev)
        M.add(o["feat"], o["spot"], o["far"], t, row)
        self.rows += self.new
        self.out = {k: v[:, 0] for k, v in out.items()}
        self.dull[:] = torch.where(self.out["felt"][:, 0] > 0, 0.0, self.dull + 1)  # so many moments ago it last felt that something was gained
        self.around = *nearby((self.out["scene"], torch.cat([o["place"], spot], 1), torch.cat([torch.ones_like(o["place"][..., 0], dtype=torch.bool), there], 1))), *gone
        T, now, col = self.trail, life, life % HOLD
        for k, v in dict(way=o["way"], yaw=o["yaw"], pads=(self.pads * 100).round().clamp(-127, 127).to(torch.int8), felt=self.out["felt"][:, :3].float().sigmoid().half()).items():
            T[k][i, col] = v
        T["state"][i, col // GRAIN] = torch.where((now % GRAIN == 0)[:, None], self.out["mind"][:, : self.brain.free].float().mean(1).to(torch.bfloat16), T["state"][i, col // GRAIN])
        pads, *rest = tried(looker(T, lambda s: s.clamp_min(0) % HOLD), (now - HOLD + AHEAD + GRAIN).clamp_min(0), now)
        with torch.autocast("cuda", torch.bfloat16):
            self.lived = self.brain.deeds(pads, self.means, self.used), *rest
        return self.out

    def digest(self, i, lo, hi):
        """Body i's trail as the learner needs it to look up its earlier ways at the moments lo to hi of its life: a dict of arrays, `first`: the moment it begins with"""
        now = int(self.t - self.birth[i])
        first = max(0, lo - (BACKWARD + 1) * GRAIN, now - HOLD + 1)
        first += -first % GRAIN
        c = torch.arange(first, hi, device=self.dev)
        out = {k: v[i][c[::GRAIN] % HOLD // GRAIN if k == "state" else c % HOLD] for k, v in self.trail.items()}
        return dict(first=first, **{k: (v.half() if v.dtype == torch.bfloat16 else v).cpu().numpy() for k, v in out.items()})

    @torch.inference_mode()
    def find(self, i, names):
        """Where on body i's picture is what is called so? names (k, WORDS) -> for each the patch most like it"""
        with torch.autocast("cuda", torch.bfloat16):
            says = self.brain.call(self.brain.words(torch.from_numpy(names).to(self.dev).float()))
        return (says.float() @ self.out["key"][i].float().T).argmax(-1).tolist()

    @torch.inference_mode()
    def order_press(self, i, button, there=False):
        """Body i shall press this button (its place among the buttons): now, or (there) when it has come to where it was sent; once, soon. None: no more"""
        self.wished[i] = 0
        if button is not None:
            self.wished[i, button], self.wish_there[i], self.wish_t[i] = 1, there, self.t

    def led_to(self):
        """Where the hands are to go -> the place from the feet (n,3), and how much they go by it (n): the next step one is told or picks oneself, else the goal, the less the older the word is and the less sure one is; and the buttons they are asked for (n,NB)"""
        next_ = self.heeds[:, 1, 3] > 0
        to = torch.where(next_[:, None], self.heeds[:, 1], self.heeds[:, 0])
        now = ~(self.wish_there & (self.wants[:, 1] > 0))
        self.wish_t[:] = torch.where(now, self.wish_t, self.t)
        self.wished *= (self.t - self.wish_t < 20)[:, None] & (self.used > 0)
        ready = float(self.led > 60)
        return to[:, :3], to[:, 3] * self.obeys * ready, self.wished * now[:, None] * ready

    @torch.inference_mode()
    def lay(self):
        """Whole moves, drawn as the hands have them in mind, to where they are pointed and with the button they are asked for; the last of them are plain ones -> pads (n, MANY, AHEAD, 4+NB); the last stretch goes on to the end"""
        n, K = self.n, MANY - PLAIN
        to, s, want = self.led_to()
        by_order = lambda much: (torch.rand(n, K, device=self.dev) < much[:, None])[..., None]  # the surer somebody is of it, the more of the ways follow; the others go as they would by themselves
        with torch.autocast("cuda", torch.bfloat16):
            goto = self.brain.moves.goto(self.brain.places(to))[:, None] * by_order(s)
            asked = want[:, None] * by_order(want.amax(-1))
            wish = self.brain.moves.wish(torch.einsum("nkb,nbd->nkd", asked, self.brain.deed(self.means).float()))
            out = self.draw(self.out["mind"], goto, wish, asked, torch.rand(n, K, MOVE, DRAWN, device=self.dev), self.means, self.used, *self.around[:3]).clone()
        return torch.cat([torch.cat([out, out[:, :, -1:].expand(-1, -1, AHEAD - out.shape[2], -1)], 2), self.plain(PLAIN)], 1)

    @torch.inference_mode()
    def plain(self, many):
        """What is there beside and behind me? Look round, some way, for some time. And what does this button do? One single button and nothing else: once, some time soon, briefly or held, or again and again as any child does who wants something to happen; standing, going on as one goes, or on the way to where one is sent. Every button gets its turn: what never comes to the hands may still be what is needed, and only who presses one alone learns what it does -> pads (n, many, AHEAD, 4+NB)"""
        n, dev, rand = self.n, self.dev, lambda *q: torch.rand(*q, device=self.dev)
        order = (rand(n, NB) + 10 * (self.used <= 0)).argsort(-1)  # those this game uses first, in any order
        have = (self.used > 0).sum(-1, keepdim=True).clamp_min(1)
        button, asked = order.gather(1, torch.arange(many, device=dev)[None] % have), self.hints.abs().amax(-1) > 0
        button = torch.where(asked.any(-1, keepdim=True) & (rand(n, many) < 0.5), (rand(n, many, NB) * asked[:, None]).argmax(-1), button)  # those the screen names just now are the first one would try
        to, s, _ = self.led_to()
        there = F.normalize(to[:, :2], dim=-1) * (s > 0)[:, None]
        how = torch.stack([torch.zeros_like(there), self.pads[:, :2], torch.where((s > 0)[:, None], there, self.pads[:, :2]), self.onward.expand(n, 2)], 1)  # stand, go on, go there, run ahead
        stick = how.gather(1, torch.randint(4, (n, many), device=dev)[..., None].expand(-1, -1, 2))
        at, long, again = torch.randint(0, AHEAD // 2, (n, many, 1), device=dev), self.longs[torch.randint(4, (n, many, 1), device=dev)], rand(n, many, 1) < 0.5
        t, every = torch.arange(AHEAD, device=dev), torch.randint(2, 6, (n, many, 1), device=dev)
        down = F.one_hot(button, NB)[:, :, None] * torch.where(again, (t >= at // 3) & ((t - at // 3) % every == 0), (t >= at) & (t < at + long))[..., None]
        look = rand(n, many, 1) < LOOK
        view = self.looks[torch.randint(len(self.looks), (n, many), device=dev)][:, :, None] * ((t < self.whiles[torch.randint(len(self.whiles), (n, many, 1), device=dev)]) & look)[..., None]
        return torch.cat([stick[:, :, None].expand(-1, -1, AHEAD, -1), view, down * ~look[..., None]], -1)

    @torch.inference_mode()
    def foresee(self, ways, who=slice(None)):
        """What would come of these ways of going on, (n,K,AHEAD,4+NB), after what was decided last -> where one would be, stretch by stretch, from the feet (n,K,L,3); how bad it would be: three times the chance to die, and that to be hurt (n,K); what it would be worth in all (n,K)"""
        run = torch.cat([self.pads[who][:, None, None].expand(-1, ways.shape[1], -1, -1), ways[:, :, :-1]], 2)
        with torch.autocast("cuda", torch.bfloat16):
            e = self.what_if(self.out["mind"][who], self.brain.deeds(run, self.means[who], self.used[who], self.hints[who]), tuple(x[who] for x in self.around), self.heeds[who], tuple(x[who] for x in self.lived))
        path, comes = SINH(e["way"].float()), e["events"].float().sigmoid()
        bad, near = comes.amax(2), path[..., 3]
        worth = e["worth"].float() / 2 + SUM[0] * near[..., -1] + SUM[1] * near.mean(-1) - SUM[2] * comes[..., -1, 2] + SUM[3] * comes[..., 0].mean(-1)  # the first as it was learned (yard/learn.py)
        return path[..., :3], 3 * bad[..., 2] + bad[..., 1], worth

    def newness(self, path):
        """How far from everywhere it has been in the last two minutes these ways end, 0 to 1 at four body heights and more: path (n,K,L,3) -> (n,K)"""
        now = self.t - self.birth
        when = now[:, None] - 12 * torch.arange(100, device=self.dev)
        i = torch.arange(self.n, device=self.dev)[:, None]
        been = swing(self.trail["way"][i, when.clamp_min(0) % HOLD] - self.memo["way"][:, None], self.memo["yaw"][:, None])
        return torch.cdist(path[:, :, -1].float(), been.float()).masked_fill(when[:, None] < 0, 1e6).amin(-1).clamp_max(4) / 4

    @torch.inference_mode()
    def thoughts(self, many=16, who=None):
        """Ways of going on after what was just decided that are worth trying out in copies of the game: what it means to do, what it holds for the best of all it can think of, however odd, what the hands just have in mind, and what nobody would think of.
        From what comes of its own ideas, and only from that, it learns to foresee: the teacher's ways know more than it does and give away how they end. who: for which bodies (their places), else for all n -> pads (n, many, AHEAD, 4+NB)"""
        who = torch.arange(self.n, device=self.dev) if who is None else who
        n, dev, each, rand = len(who), self.dev, torch.arange(len(who), device=self.dev)[:, None], lambda *q: torch.rand(*q, device=self.dev)
        if self.ripe <= RIPE:
            return self.ways(many)[who]
        ways, path, _, worth = (x[who] for x in self.mull)
        top = worth.topk(3, 1).indices
        # odd ones: some ideas, two of them plain, with the stick held one way all along; the best of them, and those that seem to lead to some place
        odd = fan(torch.cat([ways[each, top[:, :2]], ways[each, torch.randint(MANY - PLAIN, MANY, (n, 2), device=dev)]], 1))
        odd = odd[each, rand(n, odd.shape[1]).topk(128, 1).indices]
        path_, _, worth_ = self.foresee(odd, who)
        a, d = rand(n, 2) * 2 * math.pi, torch.exp(rand(n, 2) * math.log(12)) * 0.8
        to = torch.stack([d * a.sin(), d * a.cos(), 0 * d], -1)
        told, s = (x[who] for x in self.led_to()[:2])
        to[:, 0] = torch.where((s > 0)[:, None], told, to[:, 0])
        off = (path_[:, None] - to[:, :, None, None]).norm(dim=-1)  # (n,2,K,L)
        best = torch.cat([worth_.argmax(1, keepdim=True), (off[..., -1] + off.mean(-1)).argmin(-1)], 1)
        # and what comes by chance
        L, wild = AHEAD // SEG, 1
        new = rand(n, wild, L) < 0.3
        new[..., 0] = True
        turn = (rand(n, wild, L) * 2 * math.pi).gather(-1, torch.where(new, torch.arange(L, device=dev), 0).cummax(-1).values)
        view, down = (rand(n, wild, L, 2) * 5).floor().sub(2).div(2) * (rand(n, wild, L, 1) < 0.2), (rand(n, wild, L, NB) < 0.3 * rand(n, wild, 1, 1)) & (self.used[who][:, None, None] > 0)
        chance = torch.cat([turn.sin()[..., None], turn.cos()[..., None], view, down], -1).repeat_interleave(SEG, 2)
        own = torch.cat([later(self.plan[who][:, None]), ways[each, top[:, 1:3]], ways[:, 1 : many - 12], self.plain(5)[who], odd[each, best], chance, torch.zeros_like(chance)], 1)  # the last: to do nothing at all. Of the plan the first moment is decided already; the others begin after it, as they were thought: bent at the same decisions as when they are foreseen in play, and as the hands lay them down
        return turned_by(own, self.soon[who][:, None, None])  # they are tried from the view there will be by then

    @torch.inference_mode()
    def ways(self, many):
        """Ways of going on, as the hands have them in mind -> pads (n, many, AHEAD, 4+NB)"""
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
    def decide(self, dice=None, loose=0.0):
        """Many whole ways of going on, as the hands have them in mind, and the one begun before: the one it foresees to bring most is gone on with, and thought over again at the next moment.
        loose (one number, or one for each body): how readily it takes one that seems a little worse, to see what comes of it"""
        if self.ripe > RIPE:
            n, each, free = self.n, torch.arange(self.n, device=self.dev), torch.as_tensor(loose, dtype=torch.float32).to(self.dev, non_blocking=True).expand(self.n)
            ways = self.lay()
            ways[..., 4:] *= (~self.quiet[:, None] | (self.wished > 0))[:, None, None]
            if self.plan is not None:
                plan = torch.cat([self.plan[:, 1:], self.plan[:, -1:]], 1)  # it is a way over the ground: seen from another side it reads otherwise
                plan = torch.cat([swing(plan[..., :3], (self.memo["yaw"] - self.looked)[:, None])[..., :2], plan[..., 2:]], -1)
                ways[:, 0] = torch.where(self.fresh_plan[:, None, None], ways[:, 0], plan)
            path, bad, worth = self.foresee(ways)
            if WAVES > 1:
                more = varied(ways[each[:, None], worth.topk(8, 1).indices], 8)
                ways, path, bad, worth = (torch.cat(x, 1) for x in zip((ways, path, bad, worth), (more, *self.foresee(more))))
            if NOSY:
                worth = worth + NOSY * self.newness(path)
            if KEEP:
                worth = torch.cat([worth[:, :1] + KEEP * ~self.fresh_plan[:, None], worth[:, 1:]], 1)
            if BORED:
                free = torch.maximum(free, BORED * ((self.dull - 150) / 300).clamp(0, 1))
            pick = (worth - 0.3 * free[:, None] * torch.rand_like(worth).clamp_min(1e-6).log().neg().log()).argmax(1)
            self.mull, self.plan, self.looked = (ways, path, bad, worth), ways[each, pick], self.memo["yaw"].clone()
            self.fresh_plan[:] = False
            return turned_by(self.plan[:, 0], self.soon)
        # hands that have not learned whole moves yet: a button that would be good some time in the next moments is never likely at any single one, so the urge to press it adds up until it is strong enough, for the one button that is wanted most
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
        self.before[:], self.pads[:] = self.pads.clone(), torch.from_numpy(np.asarray(pads, np.float32)).to(self.dev, non_blocking=True)
        self.wished *= ~((self.pads[:, 4:] > 0.5) & (self.before[:, 4:] < 0.5))  # it is done
        self.told = torch.cat([self.told[1:], self.pads[None]])
        if mine is not None:
            other = ~torch.as_tensor(mine).to(self.dev, non_blocking=True)
            self.fresh_urge |= other
            self.fresh_plan |= other


def later(ways):
    """The same ways one decision on (n,K,AHEAD,4+NB)"""
    return torch.cat([ways[:, :, 1:], ways[:, :, -1:]], 2)


def turned_by(pads, a):
    """The same ways over the ground (..., 4+NB), as they are to be pressed when the view has turned left by a"""
    return torch.cat([swing(pads[..., :3], a)[..., :2], pads[..., 2:]], -1)


def varied(ways, many):
    """Of each of these ways (n,J,AHEAD,4+NB) so many others that differ a little: bent from some moment on, the buttons sooner or later, or those of another of them, or standing still from some moment on -> (n,J*many,AHEAD,4+NB)"""
    n, J, L, dev = *ways.shape[:3], ways.device
    w, r, t = ways[:, :, None].repeat(1, 1, many, 1, 1).flatten(1, 2), lambda *s: torch.rand(n, J * many, *s, device=dev), torch.arange(L, device=dev)
    other = ways.gather(1, (r() * J).long()[..., None, None].expand(-1, -1, L, ways.shape[-1]))
    down = torch.where((r() < 0.3)[..., None, None], other, w)[..., 4:]
    late = (t - ((r(1) * 7).long() - 3) * (r(1) < 0.5)).clamp(0, L - 1)
    down = down.gather(2, late[..., None].expand(-1, -1, -1, down.shape[-1]))
    a = torch.randn(n, J * many, 1, device=dev) * 0.6 * (t >= r(1) * L * 0.7) * (r(1) < 0.8)
    x, y = w[..., 0] * a.cos() + w[..., 1] * a.sin(), -w[..., 0] * a.sin() + w[..., 1] * a.cos()
    go = ~((t >= r(1) * L) & (r(1) < 0.1))
    return torch.cat([(x * go)[..., None], (y * go)[..., None], w[..., 2:4], down], -1)


def bearing(round):
    """How likely each way round is, as logits (..., ROUND) -> the likeliest way, in radians to the right of where the picture looks, and how sure that is: it and its two neighbours together"""
    p = round.float().softmax(-1)
    left, right = p.roll(1, -1), p.roll(-1, -1)
    i = (left + 2 * p + right).argmax(-1)
    sure = (left + p + right).gather(-1, i[..., None])[..., 0]
    lean = ((right - left).gather(-1, i[..., None])[..., 0] / sure.clamp_min(1e-6)).clamp(-0.5, 0.5)
    return (i + lean) * 2 * math.pi / ROUND, sure


def filled(given):
    """(..., 4, 4): the goal and where to next as one was told them, and as one's own mind has picked them -> where nobody says anything one goes by oneself, the more the surer one is"""
    told, own = given[..., :2, :], given[..., 2:, :]
    return torch.cat([torch.where(told[..., 3:] > 0, told, own), own], -2)


def fan(ideas):
    """Every idea (n,J,AHEAD,4+NB) as it is, and with the stick held one way all along: 24 ways, 8 of them gently too, and at rest -> (n, J * 34, AHEAD, 4+NB)"""
    a = torch.arange(WAYS, device=ideas.device) * 2 * math.pi / WAYS
    a = torch.stack([a.sin(), a.cos()], -1)
    a = torch.cat([a, 0.55 * a[::3], 0 * a[:1]])
    ways = ideas[:, :, None].repeat(1, 1, len(a) + 1, 1, 1)
    ways[:, :, 1:, :, :2] = a[:, None]
    return ways.flatten(1, 2)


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
