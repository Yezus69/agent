"""Many games at once, all played by copies of one brain; everything any of them lives through goes to the one learner.
In each game the teacher looks ahead from time to time and says what would have been best at that very moment; who holds the gamepad, the pupil or the teacher, changes every few seconds."""
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from yard.guise import Guise
from yard.player import NB, PATCHES, SIGNS, WORDS, Brain, Player, aim_of
from yard.reader import Signs
from yard.stage import AFTER, AHEAD, H, HOME, PAD, SEG, W, Gone, Stage, metres
from yard.words import booklet, meaning

SPAN, BURN, TRIES, FORE_AT = 96, 32, 16, (30, 100, 10, 50)  # ticks in a stretch for the learner, how many of them only to remember, ways kept of those the teacher tried; how far ahead: gain soon, gain later, hurt soon, death soon
FIXED = 5  # so many decisions stand while the teacher thinks about the ones after them
LOST = -1000.0  # as in games/yard/teacher.gd: the game broke in this try
SHARP = 0.25  # how much better a way must be to count clearly more (what one gets for running a sixth of a second)
PRESS = 0.05  # how likely a button is to be pressed when nothing speaks for it or against it
NAMED = 8  # so many of the things in sight are written down with their names
OWN = 6  # so many ways of going on that the pupil has in mind are tried whenever the teacher thinks
READ, LATELY = 10, 10  # the screen is read every second; "just now" is the last second
NP = len(PAD)


def world_of(t):
    """The camera of a moment, from the truth: place, axes (right, up, forward as rows)."""
    b = t[16:25].reshape(3, 3)
    return t[25:28].copy(), np.stack([b[0], b[1], -b[2]])


def in_sight(t, far):
    """Which patch shows the goal and which the next step (-1: out of the picture, or hidden behind something). far: true metres along the view, 120 x 160"""
    cam, axes = world_of(t)
    tan, out = np.tan(np.radians(t[28]) / 2), np.full(2, -1, np.int64)
    for i, (at, size) in enumerate(((t[50:53], t[60:63]), (t[53:56], np.zeros(3)))):
        p = axes @ (at + np.array([0, max(size[1] / 2, 0.06 * t[40]), 0]) - cam)
        if t[48] > 0 and t[30] > 0 and p[2] > 0.2:
            x, y = p[0] / p[2] / tan * 0.75, p[1] / p[2] / tan
            if max(abs(x), abs(y)) < 1:
                u, v = int((x + 1) * 80), int((1 - y) * 60)
                if far[max(0, v - 1) : v + 2, max(0, u - 1) : u + 2].max() > 0.93 * p[2] - 0.3 - size.max() / 2:
                    out[i] = v // 8 * 20 + u // 8
    return out


def near(p, q):
    """Whether two patches of the picture are the same or side by side"""
    return p < PATCHES and max(abs(p % 20 - q % 20), abs(p // 20 - q // 20)) < 2


def plain(name):
    """A thing's name as one would say it"""
    return " ".join(re.sub(r"[_\d#:/\\-]+", " ", name).split()).lower() or "thing"


def named(t, far, names):
    """What is in sight and has a name -> [(the patch that shows its middle, its name)], the biggest first. far: as for in_sight"""
    cam, axes = world_of(t)
    tan, out = np.tan(np.radians(t[28]) / 2), []
    for x in t[112 : 112 + 16 * int(t[11])].reshape(-1, 16):
        name = names.get(str(int(x[1])))
        if name and x[11] > 0:
            p = axes @ (x[2:5] + np.array([0, x[9] / 2, 0]) - cam)
            if p[2] > 0.2 and abs(p[0] * 0.75) < p[2] * tan and abs(p[1]) < p[2] * tan:
                u, v = int((p[0] / p[2] / tan * 0.75 + 1) * 80), int((1 - p[1] / p[2] / tan) * 60)
                if far[max(0, v - 1) : v + 2, max(0, u - 1) : u + 2].max() > 0.93 * p[2] - 0.3 - x[8:11].max() / 2:  # nothing stands before it
                    out.append((x[8:11].max() / p[2], v // 8 * 20 + u // 8, name))
    return [(at, name) for size, at, name in sorted(out, reverse=True)[:NAMED] if size > 0.02 * tan]


def once(worth, pads, after):
    """The same way tried again with other luck counts as one way, by what came of it in the mean. Tries in which the game broke are left out."""  # (worth S, pads S AHEAD 18, after S L AFTER)
    ok = np.isfinite(worth) & (worth > LOST / 2)
    worth, pads, after = worth[ok], pads[ok], after[ok]
    if not len(worth):
        return worth, pads, after
    _, first, which = np.unique(np.round(pads.reshape(len(pads), -1), 3), axis=0, return_index=True, return_inverse=True)
    many = np.bincount(which.reshape(-1))
    mean = lambda x: np.stack([x[which.reshape(-1) == i].mean(0) for i in range(len(first))]).astype(np.float32)
    return mean(worth), pads[first], np.where((many == 1)[:, None, None], after[first], mean(after))


def advice(worth, pads):
    """What was tried at one moment as chances of every choice (yard/player.py): the better it turned out, the more it counts. Buttons were pressed by chance as well: a press is advised only as far as it did better than no press."""
    e, a = np.exp((worth - worth.max()) / SHARP), aim_of(torch.from_numpy(pads)).numpy()
    out, on = (a * (e / e.sum())[:, None]).sum(0), a[:, -NB:] > 0.5
    many, mean = on.sum(0), e.mean()
    good, else_ = ((e[:, None] * on).sum(0) + mean) / (many + 1), ((e[:, None] * ~on).sum(0) + mean) / (len(e) - many + 1)
    odds = PRESS / (1 - PRESS) * good / else_
    out[-NB:] = np.where(many > 0.5 * len(e), out[-NB:], odds / (1 + odds))  # what nearly all of them press is asked for by the moment itself
    return out


def place_told(t, told):
    """The goal and the next step as the player would be told of them: from its feet, as it looks, in body heights, and whether it is told. -> (2, 4)"""
    b = t[16:25].reshape(3, 3)
    f, tall = -b[2][[0, 2]] / max(1e-6, np.linalg.norm(b[2][[0, 2]])), max(0.1, float(t[40]))
    out = np.zeros((2, 4), np.float32)
    for i in range(2):
        if told[i] and t[48] > 0:
            d = (t[50 + 3 * i : 53 + 3 * i] - t[32:35]) / tall
            out[i] = -f[1] * d[0] + f[0] * d[2], f[0] * d[0] + f[1] * d[2], d[1], 1
    return out


def by_chance(r, before, new):
    """A pad pressed without looking; kept for a while"""
    a = r.uniform(0, 2 * np.pi)
    return np.concatenate([[np.sin(a), np.cos(a)], r.choice([-1, 0, 0, 1], 2), r.random(NB) < 0.15]).astype(np.float32) if new else before


EXTRA = ("--talk=0.5", "--feel=1")  # what is laid over all games from outside: speech boxes in half of the lives; bodies and cameras that differ a little from life to life


class Body:
    """One running game (the same one for many lives: its pictures are loaded once) and the life now lived in it."""

    def __init__(self, i, name, card, log, room=HOME):
        self.i, self.name, self.card, self.log, self.room, self.state, self.broke = i, name, card, log, room, "loading", 0
        self.stage, self.musing, self.life = Stage([name], room, card, log=log, extra=EXTRA), 0, 0

    def start(self, seed, hard, share, much):
        """much: how much of what must not matter is changed in this life (yard/guise.py)"""
        self.seed, self.hard, self.share, self.much, self.state, self.since, self.asked = seed, hard, share, much, "loading", time.time(), None
        self.luck = np.random.default_rng(seed)
        self.guise = Guise(self.luck, much)
        try:
            self.stage.start(seed, 0, hard, yes=self.guise.yes)
        except Gone:
            self.again()

    def again(self):
        """The game broke: a fresh one, and another life."""
        self.broke += 1
        self.stage.close()
        self.stage, self.musing = Stage([self.name], self.room, self.card, log=self.log, extra=EXTRA), 0
        self.start(self.seed + (1 << 23), self.hard, self.share, self.much)

    def begin(self, r, shaken=0.5):
        self.o, self.about, self.state, self.life = self.stage.now(), self.stage.card["about"], "living", self.life + 1
        self.book, self.pages, self.told = self.guise.words(self.luck, self.name, self.about, self.much), [], (0, 0)  # the booklet as this player gets it; what it read off the screen, and when; whether it is told where to go
        self.pend = np.zeros(NP, np.float32)  # decided at the last moment, pressed from this one on: one presses a tenth of a second after one sees
        self.t, self.teach, self.turns, self.until, self.deaths, self.gone = 0, False, 1, int(r.integers(4, 60)), 0, False
        self.free = r.random() < 0.5  # the pupil plays now as it would alone, now looser, to see more
        self.plan, self.plan_at, self.idle, self.block, self.coast, self.sure = None, 0, 0, -1, None, 0.0  # the teacher's plan now followed and the tick it begins at; what is pressed until there is one
        self.rows, self.table, self.heard, self.sent, self.over = [], [], {}, 0, 0
        self.fate, self.gone_by = [], 0  # gained, hurt, died at every tick; so many rows are let go
        self.points = np.zeros((3, 2), np.int64)  # for the goal, the next step, and things called by their names: how often the player pointed at it, how often it was in the picture
        self.was, self.walked, self.toward, self.stood, self.hurts, self.trace = None, 0.0, 0.0, 0, 0.0, []  # metres gone, and how many of them toward the next step; ticks before a speech box; share of its health lost
        self.shaken = 20 if r.random() < shaken else 0  # nobody gets to begin with the right way in front of him: at first the pad is pressed by chance
        self.limit = int(600 * np.exp(r.uniform(0, np.log(max(2, min(14, 1.6 * self.about.get("minutes", 6)))))))  # often short, so that many layouts are met; now and then a whole game

    def hear(self):
        """The teacher thinks aside, while the game goes on. Has it found something? Then that is what would have been best at the moment it was asked about, and its plan goes on from what was pressed since."""
        while self.musing:
            got = self.stage.mused()
            if got or time.time() - self.musing > 30:
                break
            if not (self.asked and self.asked[2] == self.turns and self.teach and self.t + 1 >= self.asked[0] + self.asked[1]):  # only when it holds the gamepad and has nothing more to press does one wait for it
                return
            time.sleep(0.001)
        else:
            return
        self.musing = 0
        if not got or not self.asked or not len(got[2][0]):
            return
        (worth, plan, (each, pads, after)), (at, fixed, drive, own) = got, self.asked
        G = self.guise
        each, pads, after = once(each, pads, after)
        if len(each) < 4:
            return
        plan, pads = G.from_game(plan), G.from_game(pads)  # as this player sees it
        tried = each, pads, after * np.array([-1.0 if G.flip else 1.0] + [1.0] * (AFTER - 1), np.float32), (np.abs(pads[:, None, fixed:] - own[:, : AHEAD - fixed]).max((2, 3)) < 0.01).any(1)
        sure, self.block = float(np.clip(0.3 + each.max() - np.median(each), 0.3, 3.0)), at  # the more it matters there what one does
        self.heard[at] = tried, fixed, sure
        if drive == self.turns and self.teach:
            self.idle = 0 if self.coast is None else fixed  # so many decisions at its beginning were only waiting for the teacher
            self.plan, self.plan_at, self.sure, self.coast = plan, at, 0.2, None  # to go on with a plan is worth little to learn from: what was tried out at a moment is

    def made(self, now):
        """How far one went in this moment and how much of it toward what comes next: that tells who finds the way from who only runs"""
        old, self.was = self.was, now[:64].copy()
        self.stood += now[42] > 0
        if old is not None and old[48] > 0 and not (old[57] or old[42] or now[42] or now[7]):
            go, to = now[[32, 34]] - old[[32, 34]], old[[53, 55]] - old[[32, 34]]
            flat, far = np.hypot(*go), np.hypot(*to)
            if flat < 3.5 and far > 1:
                self.walked, self.toward = self.walked + flat, self.toward + go @ to / far

    def decide(self, idea):
        """-> what to press a tenth of a second from now, what the teacher says to it, how much it matters"""
        k = self.t + 1 - self.plan_at
        if self.o["ended"]:
            return np.zeros(NP, np.float32), None, 0.0
        if self.t < self.shaken:
            return by_chance(self.luck, self.pend, self.t % 5 == 0), None, 0.0
        if self.teach and self.plan is not None and k < AHEAD:
            return (self.plan[k], self.plan[k], self.sure) if k >= self.idle else (self.plan[k], None, 0.0)
        if self.teach and self.coast is not None:
            return self.coast, None, 0.0
        return idea, None, 0.0

    def ask(self, do, copies, r, own):
        """Who holds the gamepad next, and what the teacher shall think about, if anything: the next moment, at which `do` will be pressed. own: ways of going on after it that the pupil has in mind"""
        if self.t >= self.until:
            was, self.teach, self.until, self.free = self.teach, r.random() < self.share, self.t + int(r.integers(12, 80)), r.random() < 0.5
            self.told = [(0, 0), (0, 0), (0, 0), (1, 0), (0, 1), (1, 1)][r.integers(6)]
            if was != self.teach:
                self.turns, self.plan, self.coast = self.turns + 1, None, None
        if self.musing or self.o["ended"] or self.t < self.shaken:
            return
        at, gone, k = self.t + 1, 0, self.t + 1 - self.plan_at
        if not self.teach:
            if (self.t + self.i) % 4:
                return
            fixed, copies = [do], copies * 5 // 6  # more moments rather than more ways
        elif self.plan is None or k + FIXED > AHEAD:
            self.plan, self.coast = None, do
            fixed = [do] * FIXED
        elif k < 4:
            return
        else:
            fixed, gone = self.plan[k : k + FIXED], k if self.block == self.plan_at else 0
        self.musing, self.asked = time.time(), (at, len(fixed), self.turns if self.teach else 0, own)
        self.stage.think(copies, None, self.guise.to_game(np.stack(fixed)), gone, self.guise.to_game(own))


class Crowd:
    def __init__(self, games, n, dev, eyes, card=0, seed=0, copies=24, share=0.7, hard=(0.0, 0.5), log=None, learn=True, loose=0.5, blind=False, lives=None, room=HOME, first=0, ponder=0, fast=False, much=0.0, told=None, by="pupil"):
        """n bodies, each in one of the games (first: with which one to begin the round). lives: a list of (game, seed, hard) to be played once each, otherwise by chance and for ever. ponder: how many ways to try out in the head before every press. fast: see Player.
        much: how much of what must not matter differs from life to life. told: always (1, 0) to be told the goal, (0, 1) the next step, (0, 0) nothing.
        by: who plays instead of the pupil, to have something to compare it with: "forward" (runs on and jumps, without looking), "chance" """
        self.n, self.copies, self.share, self.hard, self.learn, self.loose, self.blind, self.lives, self.ponder, self.much, self.told = n, copies, share, hard, learn, loose, blind, lives, ponder, much, told
        self.r, self.dev, self.games = np.random.default_rng(seed), torch.device(dev), games
        self.dice = torch.Generator(device=self.dev).manual_seed(seed)
        self.brain = Brain()
        self.player, self.signs = Player(eyes, self.brain, n, dev, fast=fast), Signs(dev)
        self.hands = ThreadPoolExecutor(8)
        at = [(first + i) % len(games) for i in range(n)]
        self.bodies = list(self.hands.map(lambda i: Body(i, games[at[i]], card, log, room), range(n)))
        self.done, self.ticks, self.beat, self.blank, self.books = [], 0, 0, np.zeros((H, W, 3), np.uint8), []
        self.names, self.by = {}, by  # every name met so far, in numbers
        self.cones = torch.eye(3, device=self.dev).repeat(n, 1, 1), torch.ones(n, 1, 1, 1, device=self.dev)
        self.spent = np.zeros(3)  # seconds: seeing, deciding and writing down, waiting for the games
        [self._start(b) for b in self.bodies]

    def load(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.brain.take(ck["brain"])
        return ck.get("step", 0)

    def _start(self, b):
        life = int(self.r.integers(1 << 23)), float(self.r.uniform(*self.hard))
        if self.lives is None:  # games may come and go while the learning goes on: every one gets its share of the bodies
            many = Counter(x.name for x in self.bodies)
            least = min(self.games, key=lambda g: (many[g], self.r.random()))
            if b.name not in self.games or many[b.name] > many[least] + 1:
                b.stage.close()
                b.name = least
                b.stage, b.musing = Stage([least], b.room, b.card, log=b.log, extra=EXTRA), 0
        else:
            mine = [x for x in self.lives if x[0] == b.name] or self.lives[:1]
            if not mine:
                b.state = "resting"
                return
            if mine[0][0] != b.name:
                b.stage.close()
                b.name = mine[0][0]
                b.stage, b.musing = Stage([b.name], b.room, b.card, log=b.log, extra=EXTRA), 0
            self.lives.remove(mine[0])
            life = mine[0][1:]
        b.start(*life, self.share, self.much)

    def _ready(self):
        """Lives that have been laid out by now begin."""
        for b in self.bodies:
            if b.state == "loading":
                try:
                    if b.stage.begun():
                        b.begin(self.r, 0.5 if self.lives is None else 1.0)
                        page = booklet(b.book, self.signs.read)
                        self.player.begin(b.i, *page)
                        if self.learn:
                            self.books.append((json.dumps(b.book), [x.half() if x.is_floating_point() else x for x in page]))
                        self.cones[0][b.i], self.cones[1][b.i] = (torch.from_numpy(b.guise.cone[0]).to(self.dev), b.guise.cone[1]) if b.guise.cone else (torch.eye(3, device=self.dev), 1.0)
                    elif time.time() - b.since > 120:
                        raise Gone(f"{b.name} {b.seed} does not begin")
                except Gone as e:
                    print("broke at the start of a life:", e, flush=True)
                    b.again()

    def tick(self):
        """A tenth of a second in every game that is ready. -> finished stretches for the learner"""
        clock = [time.time()]
        self._ready()
        B = [b for b in self.bodies if b.state == "living"]
        if not B:
            time.sleep(0.02)
            return []
        rgb = self.seen = np.stack([b.o["rgb"] if b.state == "living" else self.blank for b in self.bodies])
        was = {b.i: (b.guise.truth(b.o["truth"]), b.o["depth"][:, :: -1 if b.guise.flip else 1].copy(), b.pend) for b in B}
        was_names = {b.i: b.stage.names() for b in B}
        if not self.blind and self.by == "pupil":  # words are read aside, once a second and at the first moment
            for (b, life), page in self.signs.got(wait=False):
                if b.life == life and b.state == "living":
                    page = b.guise.page(page)
                    self.player.signs(b.i, page)
                    b.pages.append((b.t, page))
            who = [b for b in B if self.beat % READ == 0 or b.t == 0]
            self.signs.look(rgb[[b.i for b in who]], [(b, b.life) for b in who], [b.guise.renamed for b in who])
        self.beat += 1
        given = np.zeros((self.n, 2, 4), np.float32)
        for b in B:
            given[b.i] = place_told(was[b.i][0], self.told or b.told)
        self.player.given[:] = torch.from_numpy(given).to(self.dev)
        for b in B:
            if not b.gone:
                b.stage.press(b.guise.to_game(b.pend), aside=True)  # the games go on while the player thinks about what it has just seen
        small = F.avg_pool2d(torch.from_numpy(rgb).to(self.dev).permute(0, 3, 1, 2).float(), 2).permute(0, 2, 3, 1)
        if self.much:
            flip = torch.tensor([b.guise.flip for b in self.bodies], device=self.dev)[:, None, None, None]
            small = torch.where(flip, small.flip(2), small)
            small = (torch.einsum("nhwc,ndc->nhwd", small / 255, self.cones[0]).clamp(0, 1) ** self.cones[1]) * 255
        small = small.round().clamp(0, 255).to(torch.uint8).contiguous()
        if self.by == "pupil":
            self.player.act(small * 0 if self.blind else small)
        if self.by != "pupil":
            idea = np.stack([by_chance(self.r, b.pend, b.t % 5 == 0) if self.by == "chance" else np.array([0, 1, 0, 0, b.t % 6 < 3] + [0] * (NB - 1), np.float32) for b in [x if x.state == "living" else B[0] for x in self.bodies]])
        elif self.ponder:
            idea = self.player.ponder(self.ponder).cpu().numpy()
        else:
            idea = self.player.decide(self.dice, torch.tensor([self.loose * (b.state == "living" and b.free or not self.learn) for b in self.bodies])).cpu().numpy()
        if self.learn:
            M, own, mine = self.player.memo, self.player.eyes.own, self.player.ways(OWN).cpu().numpy()
            keep = {k: M[k].float().cpu().numpy() for k in ("body", "way", "yaw", "spot", "far")}
            keep.update(feat=M["feat"].cpu().numpy(), map=M["map"].cpu().numpy(), k=M["k"].cpu().numpy(), small=small.cpu().numpy(), last=self.player.told[0].cpu().numpy(), **{k: own[k].float().cpu().numpy() for k in ("tilt", "scale", "feet")})
        elif self.by == "pupil":
            picks = self.player.out["point"][..., :-1].argmax(-1).cpu().numpy()
            for b in B:
                t, depth, _ = was[b.i]
                for k, at in enumerate(in_sight(t, metres(depth, t[29], t[30]))):
                    if at >= 0 and not (k == 0 and t[57] > 0):
                        b.points[k] += near(picks[b.i, k], at), 1
        clock.append(time.time())
        work = []
        for b in B:
            if self.learn:
                b.hear()
            do, say, sure = b.decide(idea[b.i])
            truth, depth, press = was[b.i]
            b.pend = do
            b.calls = named(truth, metres(depth, truth[29], truth[30]), was_names[b.i]) if self.by == "pupil" and was_names[b.i] and truth[30] > 0 else []
            for _, name in b.calls:
                if name not in self.names:
                    self.names[name] = meaning(self.signs.read([plain(name)])[0]).half().numpy()
            if not self.learn and b.calls:
                spots = self.player.find(b.i, np.stack([self.names[x] for _, x in b.calls]))
                b.points[2] += sum(near(p, at) for p, (at, _) in zip(spots, b.calls)), len(b.calls)
            if self.learn:
                work.append((b, truth, depth, say, sure, do, press, b.teach))
                if not b.gone:
                    try:
                        b.ask(do, self.copies, self.r, mine[b.i])
                    except Gone as e:
                        print("a game broke:", b.name, b.seed, e, flush=True)
                        b.gone = True
        if self.by == "pupil":
            self.player.pressed([b.pend if b.state == "living" else np.zeros(NP, np.float32) for b in self.bodies], [not (b.state == "living" and b.teach) for b in self.bodies])
        list(self.hands.map(lambda w: self._keep(*w, given[w[0].i], keep), work))  # while the games go on
        clock.append(time.time())
        out = []
        for b in B:
            b.t += 1
            self.ticks += 1
            if not b.gone:
                try:
                    b.stage._wait(90)
                    b.o = b.stage.now()
                    b.made(b.o["truth"])
                    b.hurts += float(b.o["hurt"])
                    if not self.learn:
                        b.trace.append(np.concatenate([b.was, b.pend]))
                except Gone as e:
                    print("a game broke:", b.name, b.seed, e, flush=True)
                    b.gone = True
            b.over += b.o["ended"] > 0
            b.deaths += int(b.o["died"]) if not b.gone else 0
            apart = not b.gone and not b.o["same"]
            last = b.gone or apart or b.over > 0 or b.t >= b.limit
            if self.learn:
                if last and not (b.gone or apart):  # what the last press led to
                    b.fate.append((b.o["gain"] > 0, b.o["hurt"] > 0, b.o["died"] > 0))
                out += self._cut(b, last)
            if last:
                self.done.append(dict(game=b.name, seed=b.seed, hard=round(b.hard, 2), end="broke" if b.gone else "apart" if apart else ["time", "lost", "won"][b.o["ended"]], progress=round(float(b.o["progress"]), 3), ticks=b.t, share=round(b.share, 2), deaths=b.deaths, steer=round(float(b.toward / max(1, b.walked)), 3), toward=round(float(b.toward) / max(1, b.t) * 10, 3), walked=round(float(b.walked)), stood=b.stood / 10, hurt=round(b.hurts, 2), points=b.points.tolist(), **({} if self.learn else dict(trace=np.array(b.trace, np.float32)))))
                if b.gone:
                    b.again()
                else:
                    self._start(b)
        self.spent += np.diff([*clock, time.time()])
        return out

    # ---- what the learner gets
    def _keep(self, b, t, depth, say, sure, do, press, teach, given, k):
        i, (cam, axes) = b.i, world_of(t)
        deep = metres(depth, t[29], t[30]) if t[30] > 0 else np.zeros((120, 160), np.float32)
        far = deep[4::8, 4::8]  # true metres along the view at the middle of every patch
        ok, jpg = cv2.imencode(".jpg", k["small"][i][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
        tan = np.tan(np.radians(t[28]) / 2)
        x, y = (np.arange(20) + 0.5) / 10 - 1, 1 - (np.arange(15) + 0.5) / 7.5
        ray = np.stack(np.broadcast_arrays(x[None] * tan * 4 / 3, y[:, None] * tan, 1.0), -1).reshape(-1, 3) @ axes
        true = cam + ray * np.minimum(far.reshape(-1, 1), 900)
        n = len(b.table)
        b.table.append((k["feat"][i], k["spot"][i], true[k["k"][i]].astype(np.float32), np.full(len(k["k"][i]), b.t, np.int32)))
        b.rows.append(dict(jpg=jpg, body=k["body"][i].astype(np.float16), way=k["way"][i], yaw=k["yaw"][i], tilt=k["tilt"][i], scale=k["scale"][i], feet=k["feet"][i], map=k["map"][i].astype(np.int32), true=true.astype(np.float32), last=k["last"][i], press=press,
                           say=np.zeros(NP, np.float32) if say is None else np.asarray(say, np.float32), sure=0.0 if say is None else sure, do=np.asarray(do, np.float32), goal=t[50:53].copy(), next=t[53:56].copy(), want=float(t[48]), looking=float(t[57]), size=t[60:63].copy(), me=t[32:35].copy(), tall=float(t[40]), front=axes[2][[0, 2]] / max(1e-6, np.linalg.norm(axes[2][[0, 2]])),
                           progress=float(t[3]), health=float(t[4]), teach=teach, given=given, sight=in_sight(t, deep), calls=b.calls))
        b.fate.append((t[5] > 0, t[6] > 0, t[7] > 0))

    def _cut(self, b, last):
        """Stretches whose near future is known by now."""
        out, n = [], len(b.rows)
        while b.sent + SPAN <= n and (last or b.sent + SPAN + max(FORE_AT) <= n):
            out.append(self._pack(b, b.sent, b.sent + SPAN))
            b.sent += SPAN - BURN
        if last and n >= 24 and (not b.sent or b.sent + BURN < n):
            out.append(self._pack(b, max(0, n - SPAN), n))
        elif not last:  # what is behind is not needed again
            keep = min(b.sent, n - SPAN) - 1
            for j in range(b.gone_by, keep):
                b.rows[j] = None
                b.heard.pop(j, None)
            b.gone_by = max(b.gone_by, keep)
            while len(b.pages) > 1 and b.pages[1][0] <= b.gone_by:
                b.pages.pop(0)
        return out

    @staticmethod
    def _tries(tried, row):
        """Some of the ways that were tried at one moment: the best, whatever ended badly or well, what the pupil had in mind, and others by chance. -> pads, what came of them (seen from the body, in body heights), events, worth, which were the pupil's"""
        v, p, a, own = tried
        odd = np.where((a[:, -1, 4:7] > 0).any(-1))[0]
        pick = list(dict.fromkeys([int(v.argmax()), *np.random.permutation(odd)[:2].tolist(), *np.where(own)[0].tolist(), *np.random.permutation(len(v)).tolist()]))[:TRIES]
        pick = np.random.permutation(pick + np.random.choice(pick, TRIES - len(pick)).tolist())  # in no order that says anything
        p = p.copy()  # who dies presses nothing afterwards. What is tried must not say how it ended: what follows then is taken from a way that went on
        dead = a[:, :, 6] > 0
        alive = np.where(~dead[:, -1])[0]
        for j in np.where(dead[:, -1])[0]:
            s = SEG * (int(dead[j].argmax()) + 1)
            p[j, s:] = p[np.random.choice(alive), s:] if len(alive) else p[j, s - 1]
        f, w = row["front"], a[pick, :, :3]
        way = np.stack([-f[1] * w[..., 0] + f[0] * w[..., 2], f[0] * w[..., 0] + f[1] * w[..., 2], w[..., 1], a[pick, :, 3]], -1) / row["tall"]
        return np.round(p[pick] * 100).astype(np.int8), way.astype(np.float16), a[pick, :, 4:].astype(np.float16), v[pick].astype(np.float16), own[pick]

    def _pack(self, b, lo, hi):
        R = b.rows[lo:hi]
        T = len(R)
        lines = np.stack([r["map"] for r in R])
        used = np.unique(lines)
        used = used[used >= 0]
        new = self.player.new
        look = lambda j: np.concatenate([b.table[u // new][j][u % new][None] for u in used]) if len(used) else np.zeros((0, *b.table[0][j].shape[1:]), b.table[0][j].dtype)
        at = np.where(lines >= 0, np.searchsorted(used, np.maximum(lines, 0)), -1).astype(np.int16)
        fore, known = np.zeros((T, 4), np.float32), bool(b.over)
        G, Hu, D = np.array(b.fate[lo : hi + max(FORE_AT) + 1], np.float32).T
        for t in range(T):
            s = t + 1
            fore[t] = G[s : s + FORE_AT[0]].any(), G[s : s + FORE_AT[1]].any(), Hu[s : s + FORE_AT[2]].any(), D[s : s + FORE_AT[3]].any()
        far = (fore > 0) | known | (np.arange(T)[:, None] + np.array(FORE_AT) < len(G))  # where the life was only cut off, nobody knows what would have come
        f = lambda k, t=np.float32: np.stack([np.asarray(r[k], t) for r in R])
        aim, sure, at_try, tries = aim_of(torch.from_numpy(f("say"))).numpy(), f("sure"), [], []
        for ask, (tried, fixed, much) in b.heard.items():
            t = ask + fixed - 1  # what is chosen here is the first that was free in all of those tries: every one of them has a say in what is good here, by what came of it
            if lo <= t < hi and all(b.rows[ask + j] is not None and np.abs(b.rows[ask + j]["press"] - tried[1][0, j]).max() < 0.02 for j in range(fixed)):  # unless something else was pressed on the way there
                aim[t - lo], sure[t - lo] = advice(tried[0], tried[1][:, fixed]), much
            if lo <= ask < hi:
                at_try.append(ask - lo), tries.append(self._tries(tried, b.rows[ask]))
        tries = [np.stack(x) for x in zip(*tries)]
        felt = np.stack([np.concatenate([np.array(b.fate[max(0, t - LATELY + 1) : t + 1], np.float32).max(0), [b.rows[t]["health"], b.rows[t]["progress"]]]) for t in range(lo, hi)])
        # what was read: pages of words, each word kept once
        pages = [(max(0, t - lo), g) for j, (t, g) in enumerate(b.pages) if t < hi and (j + 1 == len(b.pages) or b.pages[j + 1][0] > lo)]
        word, page, line, on = {}, np.full(T, -1, np.int16), np.full((max(1, len(pages)), SIGNS), -1, np.int16), np.zeros((max(1, len(pages)), SIGNS, 4), np.float16)
        for j, (t, g) in enumerate(pages):
            page[t:] = j
            on[j, : len(g["at"])] = g["at"]
            for q, key in enumerate(g["keys"]):
                line[j, q] = word.setdefault(key, (len(word), g["vec"][q]))[0]
        call, calls = {}, np.full((T, NAMED, 2), -1, np.int16)  # what is in sight: which patch, which name
        for j, r in enumerate(R):
            for q, (at_, name) in enumerate(r["calls"]):
                calls[j, q] = at_, call.setdefault(name, len(call))
        read = dict(calls=calls, names=list(call), called=np.stack([self.names[x] for x in call]) if call else np.zeros((0, WORDS), np.float16), sign=np.stack([v for _, v in word.values()]) if word else np.zeros((0, WORDS), np.float16), sign_line=line, sign_at=on, page=page)
        return dict(game=b.name, about=json.dumps(b.book), flip=b.guise.flip, seed=b.seed, hard=b.hard, start=lo, first=lo == 0, burn=b.sent + BURN - lo if b.sent else 0, before=R[0]["jpg"] if lo == 0 else b.rows[lo - 1]["jpg"], jpg=[r["jpg"] for r in R],
                    body=f("body", np.float16), fore=fore, fore_known=far.astype(np.float32), tried=np.array(at_try, np.int64), tries=tries, aim=aim.astype(np.float16), sure=sure, map=at, feat=look(0), spot=look(1), tspot=look(2), when=look(3), **{k: f(k) for k in ("way", "yaw", "tilt", "scale", "feet", "last", "press", "do", "goal", "next", "want", "looking", "size", "me", "tall", "front", "progress", "health", "teach", "given")}, sight=f("sight", np.int64), felt=felt.astype(np.float32), **read, true=f("true", np.float16 if np.abs(R[0]["true"]).max() < 2000 else np.float32))

    def close(self):
        for b in self.bodies:
            b.stage.close()
