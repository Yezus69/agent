"""A body with a notebook: it acts ten times a second and looks up, at every moment, what it noted about moments like this one.

A note is a moment as the body itself remembers it (the state of its memory just then) and what goes with it: that it was
hurt right after, that its blow counted or bounced off, or words that somebody slower wrote afterwards about what to do there.
On the first page stand a few rules, words about the whole fight, which it can read at any moment. Reading takes no time and
needs no practice in the new game: a note changes what the body does the next time a moment looks alike."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STICKS = np.round([(0, 0)] + [(127 * math.sin(k * math.pi / 8), 127 * math.cos(k * math.pi / 8)) for k in range(16)]
                  + [(57 * math.sin(k * math.pi / 4), 57 * math.cos(k * math.pi / 4)) for k in range(8)]).astype(np.int32)
LOOKS = np.array([(0, 0), (-127, 0), (127, 0), (-50, 0), (50, 0), (0, 90), (0, -90)], np.int32)
S, L, B = len(STICKS), len(LOOKS), 14
WORDS = 768
STAY, STILL, RARE = 4.0, 3.0, -2.6  # hands without a reason: the thumb stays where it is, the view rests, a button now and then
HURT, LANDED, BOUNCED, TOLD = range(4)  # kinds of notes


def pads(act):
    """[n, 3]: stick, look, buttons as bits -> what the fleet wants"""
    return STICKS[act[:, 0]], LOOKS[act[:, 1]], act[:, 2]


class Block(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.a, self.b = nn.Conv2d(n, n, 3, 1, 1), nn.Conv2d(n, n, 3, 1, 1)
        nn.init.zeros_(self.b.weight), nn.init.zeros_(self.b.bias)

    def forward(self, x):
        return x + self.b(F.relu(self.a(F.relu(x))))


class Eyes(nn.Module):
    """Two pictures a tenth of a second apart, uint8 [n, 120, 160, 3]"""
    def __init__(self, size, wide=1):
        super().__init__()
        a, b, c = 32 * wide, 64 * wide, 128 * wide
        self.net = nn.Sequential(nn.Conv2d(6, a, 8, 4, 2), nn.ReLU(), nn.Conv2d(a, b, 4, 2, 1), Block(b), nn.ReLU(), nn.Conv2d(b, c, 3, 2, 1), Block(c),
                                 Block(c), nn.ReLU(), nn.Flatten(), nn.Linear(c * 8 * 10, size), nn.LayerNorm(size), nn.ReLU())

    def look(self, now, before):
        """-> what they see, and the maps on the way there: a place in them stands for 4 x 4, 8 x 8 and 16 x 16 dots"""
        x = torch.cat([now, before], -1).permute(0, 3, 1, 2).to(memory_format=torch.channels_last).float() / 255 - 0.5
        near = self.net[:2](x)
        fine = self.net[2:5](near)
        broad = self.net[5:9](fine)
        return self.net[9:](broad), (near, fine, broad)

    def forward(self, now, before):
        return self.look(now, before)[0]


class Find(nn.Module):
    """A few words name a thing: where in the picture is it? Every place in the maps of the eyes has a key and the words ask a question; the place whose key
    answers best is where one looks. What is there, and where that is, is added to what the eyes see."""
    ROWS, COLUMNS, KEY = 15, 20, 64

    def __init__(self, size, wide=1):
        super().__init__()
        self.near, self.fine, self.broad = nn.Conv2d(32 * wide, self.KEY, 2, 2), nn.Conv2d(64 * wide, self.KEY, 1), nn.Conv2d(128 * wide, self.KEY, 1)
        self.ask = nn.Sequential(nn.Linear(WORDS, 128), nn.ReLU(), nn.Linear(128, self.KEY + 1))  # and how much speaks for "not in the picture"
        self.use = nn.Sequential(nn.Linear(self.KEY + self.ROWS + self.COLUMNS + 5, 128), nn.ReLU(), nn.Linear(128, size))
        nn.init.zeros_(self.use[-1].weight), nn.init.zeros_(self.use[-1].bias)
        self.register_buffer("row", torch.arange(self.ROWS).repeat_interleave(self.COLUMNS), persistent=False)
        self.register_buffer("column", torch.arange(self.COLUMNS).repeat(self.ROWS), persistent=False)
        self.register_buffer("place", torch.arange(self.ROWS * self.COLUMNS), persistent=False)

    def keys(self, maps):
        """-> [n, KEY, places]"""
        near, fine, broad = maps
        return (self.near(near) + self.fine(fine) + F.interpolate(self.broad(broad), scale_factor=2.0)[:, :, :self.ROWS]).flatten(2)

    def score(self, keys, words):
        """keys [n, KEY, places], words [n, k, WORDS] -> [n, k, places + 1]: how well each place fits, and last that it is nowhere"""
        ask, none = self.ask(words).split([self.KEY, 1], -1)
        return torch.cat([ask @ keys / self.KEY ** 0.5, none], -1).float()

    def forward(self, keys, words):
        """words [n, WORDS]; zeros name nothing"""
        score, x, y = self.score(keys, words[:, None])[:, 0], self.column / 9.5 - 1, self.row / 7.0 - 1
        with torch.autocast(words.device.type, enabled=False):
            chance = score.softmax(-1)[:, :-1]  # of every place
            there = chance.sum(-1, keepdim=True)
            best = F.avg_pool2d(chance.unflatten(1, (1, self.ROWS, self.COLUMNS)), 3, 1, 1).flatten(1).argmax(-1, keepdim=True)  # of several such things the one that shows most
            here = chance * ((self.row - self.row[best]).abs() <= 2) * ((self.column - self.column[best]).abs() <= 2)
            sure = here.sum(-1, keepdim=True)
            here = here / sure.clamp(min=1e-6)
            grid, x_, y_ = here.unflatten(1, (self.ROWS, self.COLUMNS)), (here * x).sum(-1, keepdim=True), (here * y).sum(-1, keepdim=True)
            wide = (here * ((x - x_) ** 2 + (y - y_) ** 2)).sum(-1, keepdim=True).clamp(min=1e-6).sqrt()
            told = torch.cat([torch.cat([(keys.float() @ here[..., None])[..., 0], grid.sum(1), grid.sum(2), x_, y_, wide], -1) * there, there, sure], -1)
        return self.use(told) * (words != 0).any(-1, keepdim=True)


class Lent(nn.Module):
    """What DINOv3, frozen, makes of the picture and of the one before, patch by patch: what things look like need not be learned anew in every
    game, only where they matter"""
    GRID = (7, 10)

    def __init__(self, size, wide=64):
        super().__init__()
        self.part = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, wide))
        self.net = nn.Sequential(nn.Conv2d(2 * wide, 128, 3, 1, 1), nn.ReLU(), Block(128), nn.ReLU(), nn.Flatten(), nn.Linear(128 * self.GRID[0] * self.GRID[1], size),
                                 nn.LayerNorm(size), nn.ReLU())

    def forward(self, now, before):
        """[n, patches, 384] each"""
        return self.net(torch.cat([self.part(now.float()), self.part(before.float())], -1).transpose(1, 2).unflatten(2, self.GRID))


class Body(nn.Module):
    def __init__(self, facts, truth, size=512, read=128, lent=False, finds=False):
        """facts: how many numbers it sees in place of pictures (0: it has eyes); truth: how many numbers the critic sees; lent: it has DINO's eyes beside its own;
        finds: it can look for what words name, and notices more of what happens"""
        super().__init__()
        self.size = size
        if lent:
            self.lent = Lent(size)
        self.eyes = nn.Sequential(nn.Linear(facts, size), nn.LayerNorm(size), nn.ReLU(), nn.Linear(size, size), nn.ReLU()) if facts else Eyes(size)
        self.goal, self.last = nn.Linear(WORDS, 64), nn.Linear(S + L + B, 64)
        self.memory, self.settle = nn.GRUCell(size + 128, size), nn.LayerNorm(size)
        self.ask, self.key = nn.Linear(size, read), nn.Linear(size, read)
        self.kind, self.word = nn.Embedding(4, read), nn.Linear(WORDS, read, bias=False)
        self.sharp, self.bar = nn.Parameter(torch.tensor(8.0)), nn.Parameter(torch.tensor(0.5))
        self.which, self.rule = nn.Linear(size, read), nn.Sequential(nn.Linear(WORDS, read), nn.ReLU(), nn.Linear(read, 2 * read))
        note = 2 * read + 5  # what reading brings: from the moments, from the rules
        self.think = nn.Sequential(nn.Linear(size + note, size), nn.ReLU())
        self.stick, self.look = nn.Linear(size, S), nn.Linear(size, L)
        self.press, self.mean = nn.Linear(size, 64), nn.Linear(WORDS, 64, bias=False)
        self.judge = nn.Sequential(nn.Linear(size + note + truth, size), nn.ReLU(), nn.Linear(size, size), nn.ReLU(), nn.Linear(size, 1))
        self.tell = nn.Linear(size, 9)  # what the foe is doing and for how long: practice only, so that the memory holds it
        self.feel = nn.Linear(size, 4)  # its own sense of what just happened: hurt, its blow did nothing special, counted, bounced off
        self.sight = nn.Linear(size, 160)  # where things are, how it moves itself: practice only, so that the eyes learn to see it
        if finds:
            self.notice = nn.Linear(size, 4)  # what else just happened, in any game: a step forward, something small and good, a foe was struck, a life was lost
            nn.init.zeros_(self.notice.weight), nn.init.constant_(self.notice.bias, -4.0)  # each of them is rare
            self.find = Find(size)
        for layer in (self.stick, self.look, self.press):
            nn.init.orthogonal_(layer.weight, 0.01)
            nn.init.zeros_(layer.bias)

    def see(self, now, before, thing):
        """thing [n, WORDS]: what that is called which matters now -> what it sees, with where that is; the keys of all places"""
        seen, maps = self.eyes.look(now, before)
        keys = self.find.keys(maps)
        return seen + self.find(keys, thing), keys

    def remember(self, seen, goal, last, memory):
        did = torch.cat([F.one_hot(last[:, 0], S), F.one_hot(last[:, 1], L), last[:, 2:3] >> torch.arange(B, device=last.device) & 1], -1).float()
        return self.memory(torch.cat([seen, self.goal(goal), self.last(did)], -1), memory)

    def keys(self, notes):
        return F.normalize(self.key(self.settle(notes)), dim=-1)

    def look_up(self, h, keys, kind, words, there, rules, given):
        """h [..., n, size]; keys [n, k, read], kind [n, k], words [n, k, WORDS], there [n, k]; rules [n, r, WORDS], given [n, r]
        -> what is read, how alike each note is"""
        q = F.normalize(self.ask(h), dim=-1)
        alike = torch.einsum("...nd,nkd->...nk", q, keys)
        gate = torch.sigmoid(self.sharp * 4 * (alike - self.bar)) * there
        what = self.kind(kind) + self.word(words)
        read = torch.einsum("...nk,nkd->...nd", gate, what) / gate.sum(-1, keepdim=True).clamp(min=1)
        most = (gate[..., None] * F.one_hot(kind, 4)).amax(-2)
        name, say = self.rule(rules).chunk(2, -1)
        weight = torch.einsum("...nd,nrd->...nr", self.which(h), name) / name.shape[-1] ** 0.5 + (given - 1) * 1e4
        weight = weight.float().softmax(-1) * given
        first = torch.einsum("...nr,nrd->...nd", weight.to(say.dtype), say)
        return torch.cat([read, most, first, weight.sum(-1, keepdim=True).to(read.dtype)], -1), alike

    def hands(self, h, read, last, mean, which=None):
        """mean: what each button does, in words [b, WORDS]; or for several games [g, b, WORDS] and which game each row plays"""
        x = self.think(torch.cat([h, read], -1))
        stick = self.stick(x) + STAY * F.one_hot(last[..., 0], S)
        look = self.look(x) + STILL * F.one_hot(torch.zeros_like(last[..., 1]), L)
        e, none = self.mean(mean), mean.abs().sum(-1) == 0  # what each button is for
        if which is not None:
            e, none = e[which], none[which]
        press = torch.einsum("...d,...bd->...b", self.press(x), e) / 8 + RARE
        return stick.float(), look.float(), press.float().masked_fill(none, -12)


def draw(stick, look, press):
    pick = lambda p: (p - torch.empty_like(p).exponential_().log()).argmax(-1)
    bits = (torch.rand_like(press) < press.sigmoid()).long()
    return torch.stack([pick(stick), pick(look), (bits << torch.arange(B, device=press.device)).sum(-1)], -1)


def weigh(stick, look, press, act, last):
    """-> log probability, how far these hands are from hands without a reason, entropy"""
    bits = (act[..., 2:3] >> torch.arange(B, device=act.device) & 1).float()
    ls, ll = stick.log_softmax(-1), look.log_softmax(-1)
    on, off = F.logsigmoid(press), F.logsigmoid(-press)
    logp = ls.gather(-1, act[..., :1]).squeeze(-1) + ll.gather(-1, act[..., 1:2]).squeeze(-1) + (bits * on + (1 - bits) * off).sum(-1)
    is_, il = (STAY * F.one_hot(last[..., 0], S)).log_softmax(-1), (STILL * F.one_hot(torch.zeros_like(last[..., 1]), L)).float().log_softmax(-1)
    can = press > -11
    r = torch.sigmoid(torch.full((), RARE, device=act.device))
    far = (is_.exp() * (is_ - ls)).sum(-1) + (il.exp() * (il - ll)).sum(-1) + ((r * (r.log() - on) + (1 - r) * ((1 - r).log() - off)) * can).sum(-1)
    p = press.sigmoid()
    spread = -(ls.exp() * ls).sum(-1) - (ll.exp() * ll).sum(-1) - ((p * on + (1 - p) * off) * can).sum(-1)
    return logp, far, spread
