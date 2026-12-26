"""The hands: pictures and the situation to reach next go in, a pad comes out, ten times a second."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from reflex.body import B, WORDS, Body
from reflex.pad import STAY, STICKS

NAMES = 1024  # situations the network can be sent to


class Block(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.a, self.b = nn.Conv2d(n, n, 3, 1, 1), nn.Conv2d(n, n, 3, 1, 1)
        nn.init.zeros_(self.b.weight), nn.init.zeros_(self.b.bias)

    def forward(self, x):
        return x + self.b(F.relu(self.a(F.relu(x))))


class Reflex(nn.Module):
    def __init__(self, pad, wide=1, size=512):
        super().__init__()
        self.pad = pad
        a, b, c = 32 * wide, 64 * wide, 128 * wide
        self.eyes = nn.Sequential(nn.Conv2d(6, a, 8, 4, 2), nn.ReLU(), nn.Conv2d(a, b, 4, 2, 1), Block(b), nn.ReLU(), nn.Conv2d(b, c, 3, 2, 1), Block(c),
                                  Block(c), nn.ReLU(), nn.Flatten(), nn.Linear(c * 8 * 10, size), nn.LayerNorm(size), nn.ReLU())
        self.goal, self.last = nn.Embedding(NAMES, 64), nn.Linear(sum(pad.sizes), 64)
        self.memory, self.settle = nn.GRUCell(size + 128, size), nn.LayerNorm(size)
        self.choose = nn.Linear(size, sum(pad.sizes))
        self.judge = nn.Sequential(nn.Linear(size + 66, size), nn.ReLU(), nn.Linear(size, 1))
        self.size = size
        nn.init.normal_(self.goal.weight, std=0.3)
        nn.init.orthogonal_(self.choose.weight, 0.01)
        nn.init.orthogonal_(self.judge[-1].weight, 0.1)
        with torch.no_grad():
            self.choose.bias.copy_(torch.tensor(pad.idle))

    def see(self, now, before, *_):
        """Two pictures a tenth of a second apart, uint8 [n, h, w, 3]"""
        x = torch.cat([now, before], -1).permute(0, 3, 1, 2).to(memory_format=torch.channels_last).float() / 255 - 0.5
        return self.eyes(x)

    def step(self, seen, goal, last, memory):
        did = torch.cat([F.one_hot(last[:, k], n) for k, n in enumerate(self.pad.sizes)], -1).float()
        memory = self.memory(torch.cat([seen, self.goal(goal), self.last(did)], -1), memory)
        out = self.choose(self.settle(memory))
        return torch.cat([out[:, :STICKS] + STAY * did[:, :STICKS], out[:, STICKS:]], -1), memory

    def value(self, memory, goal, clock):
        """clock [n, 2]: the time since the last step forward and since the life began; the hands do not see it."""
        return self.judge(torch.cat([self.settle(memory), self.goal(goal), clock], -1)).squeeze(-1)


class Voice(nn.Module):
    """What he tells himself to do next: from what he sees and remembers to the name of a place. He learns it from what he is told while he practises;
    who has learned it needs nobody who tells him."""

    def __init__(self, size, wide=128):
        super().__init__()
        self.ask, self.key = nn.Sequential(nn.Linear(2 * size, size), nn.ReLU(), nn.Linear(size, wide)), nn.Linear(WORDS, wide)

    def forward(self, seen, memory, names):
        """names [m, WORDS]: what the places are called; zeros: there is none -> [n, m], how much speaks for each"""
        x = torch.cat([seen, memory], -1)
        x = x.detach() + 0.1 * (x - x.detach())  # the eyes and the memory serve the hands first
        return (self.ask(x) @ self.key(names).T).float() / 8 - 1e4 * (names == 0).all(-1)


class Grown(nn.Module):
    """The body from our own games (body.py) at this pad: the same eyes, memory and hands; the situation to reach and the buttons are words to it.
    Its notebook stays empty here."""

    def __init__(self, pad, does=None, size=512, lent=False, finds=False, voice=False):
        """does: what each of the 14 buttons means, [B, WORDS]; finds: it looks for the thing that is named; voice: it can tell itself where to go next"""
        super().__init__()
        self.pad = pad
        self.body, self.size, self.lent, self.finds = Body(0, 96, size, lent=lent, finds=finds), size, lent, finds
        self.register_buffer("does", torch.zeros(B, WORDS) if does is None else does)
        self.register_buffer("names", torch.zeros(NAMES, WORDS))  # what each situation is called
        if finds:
            self.register_buffer("things", torch.zeros(NAMES, WORDS))  # and the thing in it that one has to find with the eyes; zeros: there is none
        self.worth = nn.Sequential(nn.Linear(size + 66, size), nn.ReLU(), nn.Linear(size, 1))
        nn.init.orthogonal_(self.worth[-1].weight, 0.1)
        self.register_buffer("empty", torch.zeros(1))
        if voice:
            self.voice = Voice(size)

    def say(self, seen, memory):
        """Where he thinks he has to go next, before he remembers this moment -> [n, NAMES]"""
        return self.voice(seen[:, :self.size], self.body.settle(memory), self.names)

    def sight(self, seen, things):
        """How sure he is that each of these things is in the picture. things [k, WORDS] -> [n, k]"""
        keys = seen[:, self.size:].unflatten(1, (self.body.find.KEY, -1))
        return 1 - self.body.find.score(keys, things.expand(len(seen), -1, -1)).softmax(-1)[..., -1]

    def see(self, now, before, parts=None, parts_before=None):
        """parts: what DINO makes of the two pictures, for a body with lent eyes"""
        seen, maps = self.body.eyes.look(now, before)
        seen = seen + self.body.lent(parts, parts_before) if self.lent else seen
        return torch.cat([seen, self.body.find.keys(maps).flatten(1)], -1) if self.finds else seen  # where a thing is depends on the goal

    def step(self, seen, goal, last, memory):
        n, pad = len(seen), self.pad
        if self.finds:
            seen, keys = seen[:, :self.size], seen[:, self.size:].unflatten(1, (self.body.find.KEY, -1))
            seen = seen + self.body.find(keys, self.things[goal])
        look = last[:, -1] if pad.views == list(range(len(pad.views))) else last.new_tensor(pad.views)[last[:, -1]]
        did = torch.stack([last[:, 0], look, sum(last[:, 1 + k] << place for k, place in enumerate(pad.places))], -1)
        memory = self.body.remember(seen, self.names[goal], did, memory)
        h = self.body.settle(memory)
        stick, look, press = self.body.hands(h, h.new_zeros(n, self.body.think[0].in_features - self.size), did, self.does)
        two = lambda p: torch.stack([torch.zeros_like(p), p], -1)
        return torch.cat([stick, *[two(press[:, place]) for place in pad.places], look[:, pad.views]], -1), memory

    def value(self, memory, goal, clock):
        return self.worth(torch.cat([self.body.settle(memory), self.body.goal(self.names[goal]), clock], -1)).squeeze(-1)
