"""Many games at once, all played by copies of one brain; everything any of them lives through goes to the one learner.
In each game the teacher looks ahead from time to time and says what would have been best at that very moment; who holds the gamepad, the pupil or the teacher, changes every few seconds."""
import json
import os
import pickle
import re
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from yard.guise import Guise
from yard.home import Sights
from yard.player import NB, PAGES, PATCHES, SIGNS, WORDS, Brain, Player, aim_of
from yard.reader import Signs, beside
from yard.sheet import EVERY, Around
from yard.stage import AFTER, AHEAD, H, HOME, PAD, RUNS, SEG, W, Gone, Stage, metres
from yard.ways import Ways
from yard.words import booklet, meaning

SPAN, BURN, TRIES, FORE_AT = 96, 32, 24, (30, 100, 10, 50)  # ticks in a stretch for the learner, how many of them only to remember, ways kept of those the teacher tried; how far ahead: gain soon, gain later, hurt soon, death soon
ROUNDS = 3  # the bodies take turns in asking the teacher, each at every sixth moment: when all ask at once, those that need the answer keep the others waiting
FIXED = 7  # so many decisions stand while the teacher thinks about the ones after them
LOST = -1000.0  # as in games/yard/teacher.gd: the game broke in this try
SHARP = 0.25  # how much better a way must be to count clearly more (what one gets for running a sixth of a second)
PRESS = 0.05  # how likely a button is to be pressed when nothing speaks for it or against it
NAMED = 12  # so many of the things in sight are written down with their names
TURN = float(os.environ.get("YARD_TURN", 360))  # seconds a body stays with one game, when there are more games than bodies: to begin with another one takes ten seconds
ALONE, PATIENCE = 0.05, 900  # so many of the lives in practice are whole games in a new layout that nobody helps with: what it has done there is what it can do. Such a life ends when nothing has come forward for so many ticks
OWN = 16  # so many ways of going on that the pupil has in mind are tried whenever the teacher thinks
READ, LATELY = 10, 10  # the screen is read every second; "just now" is the last second
NP = len(PAD)


def world_of(t):
    """The camera of a moment, from the truth: place, axes (right, up, forward as rows)."""
    b = t[16:25].reshape(3, 3)
    return t[25:28].copy(), np.stack([b[0], b[1], -b[2]])


def spotted(t, far):
    """-> who can say which patch of this moment's picture shows a place in the world (-1: out of the picture, or behind something), and how far off it is along the view. far: true metres along the view, 120 x 160"""
    cam, axes = world_of(t)
    tan = np.tan(np.radians(t[28]) / 2)

    def at(place, up, size=0.0):
        p = axes @ (place + np.array([0, up, 0]) - cam)
        if t[30] > 0 and p[2] > 0.2 and abs(p[0] * 0.75) < p[2] * tan and abs(p[1]) < p[2] * tan:
            u, v = int((p[0] / p[2] / tan * 0.75 + 1) * 80), int((1 - p[1] / p[2] / tan) * 60)
            if far[max(0, v - 1) : v + 2, max(0, u - 1) : u + 2].max() > 0.93 * p[2] - 0.3 - size / 2:  # nothing stands before it
                return v // 8 * 20 + u // 8, p[2]
        return -1, p[2]

    return at


def in_sight(t, far):
    """Which patch shows the goal and which the next step"""
    at, size = spotted(t, far), t[60:63]
    return np.array([at(t[50:53], max(size[1] / 2, 0.06 * t[40]), size.max())[0], at(t[53:56], 0.06 * t[40])[0]] if t[48] > 0 else [-1, -1], np.int64)


def near(p, q):
    """Whether two patches of the picture are the same or side by side"""
    return p < PATCHES and max(abs(p % 20 - q % 20), abs(p // 20 - q // 20)) < 2


def plain(name):
    """A thing's name as one would say it"""
    return " ".join(re.sub(r"[_\d#:/\\-]+", " ", name).split()).lower() or "thing"


def named(t, far, names, stock=()):
    """What is in sight and has a name -> [(the patch that shows its middle, its name, what it does to one: 1 good, 2 hurts, 4 can be used, -1 nobody knows)], the biggest first. far: as for in_sight. stock: what else is there out of the library (Stage.stock)"""
    look, tan, out = spotted(t, far), np.tan(np.radians(t[28]) / 2), []
    things = [(x[1], x[2:5], x[8:11], int(x[13] > 0) + 2 * int(x[14] > 0) + 4 * int(x[15] > 0)) for x in t[112 : 112 + 16 * int(t[11])].reshape(-1, 16) if x[11] > 0]
    for kind, at, size, does in [*things, *((x[0], x[2:5], x[5:8], -1) for x in stock)]:
        name = names.get(str(int(kind)))
        patch, off = look(at, size[1] / 2, size.max()) if name else (-1, 0)
        if patch >= 0:
            out.append((size.max() / off, patch, name, does))
    return [(at, name, does) for size, at, name, does in sorted(out, reverse=True)[:NAMED] if size > 0.02 * tan]


def over_ground(pads, turned):
    """The stick as the thumb held it, against the way the picture looked at every moment, said as a way over the ground: against the way it looked at the first of them. A plan is a way over the ground: where the thumb has to go depends on how the view turns meanwhile, and that nobody foresees.
    turned: how far to the right the view had turned by every moment, in radians; with -turned it goes back again"""
    c, s, x, y = np.cos(turned), np.sin(turned), pads[..., 0], pads[..., 1]
    return np.concatenate([(x * c + y * s)[..., None], (y * c - x * s)[..., None], pads[..., 2:]], -1).astype(np.float32)


def once(worth, pads, after, turned):
    """The same way tried again with other luck counts as one way, by what came of it in the mean. Tries in which the game broke are left out."""  # (worth S, pads S AHEAD 18, after S L AFTER, turned S AHEAD+1)
    ok = np.isfinite(worth) & (worth > LOST / 2)
    worth, pads, after, turned = worth[ok], pads[ok], after[ok], turned[ok]
    if not len(worth):
        return worth, pads, after, turned
    met = {}
    which = np.array([met.setdefault(x.tobytes(), len(met)) for x in np.round(pads.reshape(len(pads), -1), 3) + 0.0])
    if len(met) == len(pads):
        return worth.astype(np.float32), pads, after, turned
    first, many = np.array([(which == i).argmax() for i in range(len(met))]), np.bincount(which)
    mean = lambda x: np.stack([x[which == i].mean(0) for i in range(len(first))]).astype(np.float32)
    return mean(worth), pads[first], np.where((many == 1)[:, None, None], after[first], mean(after)), turned[first]


def its_own(pads, own, fixed):
    """Which of the tries (S,AHEAD,18) were ways the pupil had in mind (K,AHEAD,18), after `fixed` decisions that stood already -> (S,), which of them each was (S,K), and the tries, those of its own as it had them in mind: in a copy nothing is pressed any more once the game is over there, and what one learns from must not say so"""
    meant = np.concatenate([np.repeat(pads[:1, :fixed], len(own), 0), own], 1)[:, :AHEAD]
    ends = AHEAD - (np.abs(pads).max(-1) > 0)[:, ::-1].argmax(1)
    same = (np.abs(pads[:, None] - meant).max(-1) < 0.01) | (np.arange(AHEAD) >= ends[:, None])[:, None] | (np.arange(AHEAD) < fixed)
    same = same.all(-1) & ((ends > fixed + 1)[:, None] | (np.abs(own).max((1, 2)) == 0))
    mine = same.any(1)
    return mine, same, np.where(mine[:, None, None], meant[same.argmax(1)], pads)


def advice(worth, pads):
    """What was tried at one moment as chances of every choice (yard/player.py): the better it turned out, the more it counts. Buttons were pressed by chance as well: a press is advised only as far as it did better than no press."""
    e, a = np.exp((worth - worth.max()) / SHARP), aim_of(torch.from_numpy(pads)).numpy()
    out, on = (a * (e / e.sum())[:, None]).sum(0), a[:, -NB:] > 0.5
    many, mean = on.sum(0), e.mean()
    good, else_ = ((e[:, None] * on).sum(0) + mean) / (many + 1), ((e[:, None] * ~on).sum(0) + mean) / (len(e) - many + 1)
    odds = PRESS / (1 - PRESS) * good / else_
    out[-NB:] = np.where(many > 0.5 * len(e), out[-NB:], odds / (1 + odds))  # what nearly all of them press is asked for by the moment itself
    return out


def direct(me, way, tall):
    """Which places of a way can be run at in a straight line without leaving it: not the door across the moat, but the bridge before it. way (n, 3) -> (n,)"""
    p = (way - me)[:, [0, 2]]
    along = (p[None] * p[:, None]).sum(-1) / np.maximum(1e-6, (p * p).sum(-1))[:, None]  # (j, i): how far along the line to j the place i lies
    off = np.linalg.norm(p[None] - along.clip(0, 1)[..., None] * p[:, None], axis=-1)
    return np.where(np.tri(len(p), k=-1) > 0, off, 0).max(-1, initial=0) < 1.5 * tall


def onward(t):
    """Where on the way to the goal one is after so long as one thinks ahead, if one runs: that is what "where to next" means. The corners of the way lie anywhere, some right before one's feet: whoever is told only the next one does not know where it goes from there"""
    way, at, left = t[65 : 65 + 3 * int(t[64])].reshape(-1, 3) if t[64] else t[53:56][None], t[32:35], AHEAD / 10 * float(t[10]) if t[10] > 0 else 5 * float(t[40])
    for q in way:
        d = float(np.linalg.norm(q - at))
        if d > left:
            return at + (q - at) * left / d
        at, left = q, left - d
    return at.copy()


def in_picture(t):
    """Whether the place where to next, t[53:56], lies in the picture, hidden or not"""
    (cam, axes), tan = world_of(t), np.tan(np.radians(t[28]) / 2)
    x, y, far = axes @ (t[53:56] + np.array([0, 0.3 * t[40], 0]) - cam)
    return far > 0.2 and abs(x * 0.75) < far * tan and abs(y) < far * tan


def rightward(t, places, start=None):
    """How far to the right of the way the camera looks these places lie from the player (or from start), in radians"""
    f, d = world_of(t)[1][2][[0, 2]], np.asarray(places) - (t[32:35] if start is None else start)
    return np.arctan2(-f[1] * d[..., 0] + f[0] * d[..., 2], f[0] * d[..., 0] + f[1] * d[..., 2])


def ahead(t, views, most=4):
    """The way as somebody would show it who knows it: spot after spot, from each to the next one can run straight on, as long as they were seen, now or a moment ago; the last is a direction if it goes on where nobody looked.
    views: the pictures in question as (truth, metres), the newest first, or None -> [(which of them, right, down) or (direction, body heights away)]"""
    at, tall, out = t[32:35], max(0.1, float(t[40])), []
    way = t[65 : 65 + 3 * int(t[64])].reshape(-1, 3) if t[64] else t[53:56][None]
    looks = [view and spotted(*view) for view in views]
    while len(way) and len(out) < most:
        run = np.flatnonzero(direct(at, way, tall))
        far = np.linalg.norm((way - at)[:, [0, 2]], axis=1) / tall
        spot = None
        for k, look in enumerate(looks):
            seen = [(i, p) for i in run if (p := look(way[i], 0.06 * tall)[0]) >= 0] if look else ()
            if seen and (seen[-1][0] == run[-1] or far[seen[-1][0]] > 4):  # not the spot before one's feet when the way goes on out of the picture
                i, p = seen[-1]
                spot = k, (p % 20 + 0.5) / 20, (p // 20 + 0.5) / 15
                break
        if not spot:
            return out + [(float(rightward(t, way[run[-1]], at)), float(far[run[-1]]))]
        out, at, way = out + [spot], way[i], way[i + 1 :]
    return out


def lifted(t, view):
    """In which direction from the player everything lies that this picture shows: 15 x 20 patches, degrees to the right"""
    o, far = view
    cam, axes = world_of(o)
    tan, (v, u) = np.tan(np.radians(o[28]) / 2), np.mgrid[4:120:8, 4:160:8]
    ray = np.stack([(u / 80 - 1) * tan * 4 / 3, (1 - v / 60) * tan, np.ones(u.shape)], -1) @ axes
    return np.degrees(rightward(t, cam + ray * far[v, u][..., None])).round().astype(np.int16)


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


def errand(r, t, far, names):
    """Something or some place in sight to which one could be sent -> (the thing's number or 0, where it is in the world, the patch that shows it, its name or nothing). far: as for in_sight"""
    (cam, axes), look = world_of(t), spotted(t, far)
    tan, me, out = np.tan(np.radians(t[28]) / 2), t[32:35], []
    close = lambda p: 3 < np.hypot(p[0] - me[0], p[2] - me[2]) < 30 and abs(p[1] - me[1]) < 4
    for x in t[112 : 112 + 16 * int(t[11])].reshape(-1, 16):
        if x[11] > 0 and not x[14] and np.linalg.norm(x[5:8]) < 1.5 and close(x[2:5]):
            patch = look(x[2:5], x[9] / 2, x[8:11].max())[0]
            if patch >= 0:
                out.append((int(x[0]), x[2:5].copy(), patch, plain(names.get(str(int(x[1])), ""))))
    if out and r.random() < 0.6:
        return out[r.integers(len(out))]
    ray = lambda u, v: np.array([(u / 80 - 1) * tan * 4 / 3, (1 - v / 60) * tan, 1.0]) @ axes
    at = lambda u, v: cam + ray(u + 0.5, v + 0.5) * far[v, u]
    for _ in range(40):  # some ground
        u, v = int(r.integers(6, 154)), int(r.integers(45, 116))
        n = np.cross(at(u + 4, v) - at(u - 4, v), at(u, v + 3) - at(u, v - 3))
        if abs(n[1]) > 0.9 * np.linalg.norm(n) and close(at(u, v)):
            return 0, at(u, v), v // 8 * 20 + u // 8, ""


class Watcher:
    """In practice somebody watches the player, as a strong and slow mind will: it sees a picture, thinks for some seconds and then says where to go, by pointing into the picture it saw, in words, or both.
    It points a little off, is wrong now and then, its word is old when it comes, and sometimes it wants something else than the game does. So the hands learn to do what they are told and still to see for themselves."""

    SAY = ["{v} the {w}", "go to the {w}", "{w}", "now {v} the {w}!", "we need the {w}", "get to the {w}", "{v} {w}", "go for the {w} over there", "the {w} is next", "go: {w}"]
    THERE = ["go there", "over there", "go to that spot", "this way", "go where I point", "stand there"]
    WAY = ["ahead of you", "ahead to the right", "to your right", "behind you to the right", "behind you", "behind you to the left", "to your left", "ahead to the left"]

    def __init__(self, r, on):
        self.on, self.r = on, r
        self.points, self.tells, self.shows = r.random() < 0.75, r.random() < 0.65, r.random() < 0.3  # where to next; in words; what it is after in the end
        self.points |= not (self.tells or self.shows)
        self.asks_for = r.random() < 0.6  # and it asks for the button that is wanted there
        self.quick, self.sends = np.exp(r.uniform(np.log(0.5), np.log(8))), r.random() * 0.7  # seconds it needs for a thought; how often it wants something of its own
        self.asks, self.word, self.errand, self.since, self.until, self.page, self.number = int(r.integers(0, 20)), None, None, 0, 0, None, 0

    def _place(self, t, far, i, gone, flip):
        """How it would show where the goal (0) is, or how to get there (1): a point in the picture, or a direction and how far. t, far: as the game has them; gone: metres one will have made before its word comes. It is slow and knows it: of the way it shows a place that will still lie ahead then."""
        r, look, me = self.r, spotted(t, far), t[32:35]
        way = t[65 : 65 + 3 * int(t[64])].reshape(-1, 3) if i else t[50:53][None]
        ahead = np.linalg.norm(np.diff(np.concatenate([me[None], way]), axis=0), axis=1).cumsum() > gone + 2 * t[40]
        ahead[-1] = True
        p = [look(q, 0.06 * t[40])[0] for q in way]
        good = np.where(ahead & (np.array(p) >= 0) & direct(me, way, t[40]))[0]
        j = int(ahead.argmax() if not len(good) else good[-1] if r.random() < 0.6 else r.choice(good))
        p = int(r.integers(PATCHES)) if r.random() < 0.07 else p[j]
        if p >= 0:
            x = (p % 20 + 0.5 + r.normal(0, 0.7)) / 20
            return "at", (1 - x if flip else x, (p // 20 + 0.5 + r.normal(0, 0.7)) / 15)
        d, (_, axes) = (way[j] - me) / t[40], world_of(t)
        a, off = np.arctan2(d @ axes[0], d[[0, 2]] @ axes[2][[0, 2]] / max(1e-6, np.linalg.norm(axes[2][[0, 2]]))), np.hypot(d[0], d[2])
        return "way", ((-1 if flip else 1) * round(a / (np.pi / 4)) * np.pi / 4 + r.normal(0, 0.15), 8.0 if r.random() < 0.5 else float(off * np.exp(r.normal(0, 0.35))))

    def watch(self, b, player, signs, t, far, names, raw, raw_far):
        """Once a moment, after the player has seen it. t, far: truth and distances as the player sees them, raw: as the game has them. -> whether what is said to the player has changed"""
        r, new = self.r, False
        if self.errand and b.t > self.since + 2 and (raw[7] or raw[48] == 0 or raw[56] < 0.4 + 0.3 * raw[40] or b.t > self.until):  # it is there, or it will not get there
            if b.t > self.until or raw[7]:
                new = self._quiet(b, player)
            self.errand, self.asks = None, b.t + int(r.integers(0, 8))
            b.stage.errand()
        if self.word and b.t >= self.word["comes"]:
            w, self.word = self.word, None
            for k, (how, x) in w["places"].items():
                (player.order(b.i, k, x, w["seen"]) if how == "at" else player.order_way(b.i, k, *x, w["seen"]))
            for k in {0, 1} - w["places"].keys():
                player.order(b.i, k)
            if w["press"] is not None:
                player.order_press(b.i, w["press"], True)
            self.page, new, self.asks = w["line"].result() if w["line"] else None, True, b.t + int(r.integers(0, 30))
            if w["errand"]:
                self.errand, self.since, self.until, self.number = w["errand"], b.t, b.t + 100 + 12 * int(np.hypot(*(w["errand"][1] - raw[32:35])[[0, 2]])), self.number + 1
                b.stage.errand(self.number, *self.errand[:2])
        elif not self.word and not self.errand and b.t >= self.asks and t[48] > 0 and not t[42]:
            line, places, go, wait = "", {}, errand(r, raw, raw_far, names) if r.random() < self.sends else None, max(3, int(10 * self.quick * np.exp(r.normal(0, 0.3))))
            gone = b.walked / max(10, b.t) * wait  # metres, as fast as it has been so far
            if go:
                p = go[2] // 20 * 20 + 19 - go[2] % 20 if b.guise.flip else go[2]
                if self.points or not go[3] or r.random() < 0.3:
                    places[1] = "at", ((p % 20 + 0.5 + r.normal(0, 0.5)) / 20, (p // 20 + 0.5 + r.normal(0, 0.5)) / 15)
                if self.tells or not places:
                    line = self.SAY[r.integers(len(self.SAY))].format(v="go to", w=go[3]) if go[3] else self.THERE[r.integers(len(self.THERE))]
            else:
                if self.points or t[57]:
                    places[1] = self._place(raw, raw_far, 1, gone, b.guise.flip)
                if self.shows and not t[57]:
                    places[0] = self._place(raw, raw_far, 0, gone, b.guise.flip)
                if self.tells:
                    w = b.stage.wish()
                    line = "look for the {w}" if t[57] else self.SAY[r.integers(len(self.SAY))]
                    line = line.format(v=plain(w["verb"]) if w.get("verb", "go") not in ("", "go") else "go to", w=plain(w.get("what") or "goal"))
                    if (q := places.get(1)) and q[0] == "way" and r.random() < 0.6:
                        line += ", " + self.WAY[int(round(q[1][0] / (np.pi / 4))) % 8]
            self.word = dict(seen=player.t, comes=b.t + wait, places=places, line=signs.tell(line) if line else None, errand=go, press=None if go or not self.asks_for or raw[58] < 4 else b.guise.seen_as(int(raw[58])) - 4)
        return new

    def _quiet(self, b, player):
        """What it said last does not hold any more"""
        [player.order(b.i, k) for k in (0, 1)]
        self.page = None
        return True


EXTRA = ("--talk=0.5", "--feel=1")  # what is laid over all games from outside: speech boxes in half of the lives; bodies and cameras that differ a little from life to life


class Body:
    """One running game (the same one for many lives: its pictures are loaded once) and the life now lived in it."""

    def __init__(self, i, name, card, log, room=HOME, extra=EXTRA):
        self.i, self.name, self.card, self.log, self.room, self.state, self.broke = i, name, card, log, room, "loading", 0
        self.extra, self.alone, self.gate, self.tally = extra, False, False, np.zeros((OWN, 4))
        self.stage, self.musing, self.life = Stage([name], room, card, log=log, extra=extra), 0, 0

    def fresh(self, name=None):
        """The same body in a game started anew"""
        self.stage.close()
        self.name = name or self.name
        self.stage, self.musing = Stage([self.name], self.room, self.card, log=self.log, extra=self.extra), 0

    def start(self, seed, hard, share, much, practice=False, spots=False, before=(), luck=None, yes=(4, 5)):
        """much: how much of what must not matter is changed in this life (yard/guise.py). spots: whether this game knows places one can look for things at. before: what was pressed until the moment this life begins (yard/ways.py), yes: and which buttons ended a talk then. luck: for all else than the layout"""
        self.seed, self.hard, self.share, self.much, self.state, self.since, self.asked, self.kind = seed, hard, share, much, "loading", time.time(), None, (practice, spots)
        luck = seed if luck is None else luck
        self.luck = np.random.default_rng(luck)
        self.guise, r = Guise(self.luck, much), np.random.default_rng(luck + 1)
        dice = r.random()
        self.guided = practice and dice > 0.67  # in some lives it is told all along, and exactly, where the goal is and where to next: so it learns what to make of knowing it, whoever says so later, a mind or its own
        self.watched = practice and dice < 0.35  # somebody watches in this life and says where to go (Watcher)
        self.search = practice and spots and r.random() < 0.25  # and in this one nothing on the screen says where the goal is: what has not been in sight has to be looked for
        try:
            self.path, self.before, self.before_yes = list(before), len(before), tuple(yes)  # all that was pressed in this game so far
            self.stage.start(seed, 0, hard, yes=self.guise.yes, search=self.search, before=before, before_yes=yes)
        except Gone:
            self.again()

    def again(self):
        """The game broke: a fresh one, and another life."""
        self.broke += 1
        self.fresh()
        self.start(self.seed + (1 << 23), self.hard, self.share, self.much, *self.kind)

    def begin(self, r, shaken=0.5):
        self.idles = 0
        self.o, self.about, self.state, self.life = self.stage.now(), self.stage.card["about"], "living", self.life + 1
        self.book, self.pages, self.told = self.guise.words(self.luck, self.name, self.about, self.much), [], (1, 1) if self.guided else (0, 0)  # the booklet as this player gets it; what it read off the screen, and when; whether it is told where to go
        self.pend = np.zeros(NP, np.float32)  # decided at the last moment, pressed from this one on: one presses a tenth of a second after one sees
        self.t, self.teach, self.turns, self.until, self.deaths, self.gone = 0, False, 1, int(r.integers(80, 250) if self.gate else r.integers(4, 60)), 0, False
        self.first = None  # when the game first came forward, if nobody but the pupil has pressed anything until then
        self.free = r.random() < 0.5 and not self.alone  # the pupil plays now as it would alone, now looser, to see more
        self.plan, self.plan_at, self.idle, self.block, self.coast, self.sure = None, 0, 0, -1, None, 0.0  # the teacher's plan now followed and the tick it begins at; what is pressed until there is one
        self.rows, self.table, self.heard, self.sent, self.over = [], [], {}, 0, 0
        self.fate, self.gone_by = [], 0  # gained, hurt, died at every tick; so many rows are let go
        self.views = np.zeros((2, 2), np.int64)  # while the pupil played, and the teacher: at how many moments the place where to next was in the picture, and at how many there was one
        self.points = np.zeros((3, 2), np.int64)  # for the goal, the next step, and things called by their names: how often the player pointed at it, how often it was in the picture
        self.dawdled, self.stuck, self.step, self.least = 0, 0, None, 0.0  # ticks at the place where something is to be done; ticks without coming nearer to the next step, which one that is and how near it has been
        self.was, self.walked, self.toward, self.stood, self.still, self.hurts, self.trace = None, 0.0, 0.0, 0, 0, 0.0, []  # metres gone, and how many of them toward the next step; ticks before a speech box; share of its health lost
        self.far, self.came = 0.0, 0  # how far it has got, and when
        self.shaken, self.spin, self.mine = 20 if r.random() < shaken and not self.alone else 0, 0, True  # nobody gets to begin with the right way in front of him: at first the pad is pressed by chance; and now and then in between, so that one learns to find the way back; whether what is pressed is the pupil's own idea
        self.limit = int(r.integers(130, 320) if r.random() < 0.87 else 600 * np.exp(r.random() ** 1.6 * np.log(max(2, min(14, 1.6 * self.about.get("minutes", 6))))))  # most lives are short, so that many layouts are met: from few of them one learns the way by heart; about half of the time goes into long ones
        self.limit = 7200 if self.alone else self.limit + self.before // 8  # what took long to get to is worth staying at: a thousand moments are played through again in some three seconds
        self.named = {}  # buttons the screen has named so far, and when first
        self.read, self.watcher, self.diary, self.notes, self.around = None, Watcher(r, self.watched), [], {}, Around()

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
        (worth, plan, (each, pads, after, turned)), (at, fixed, drive, own) = got, self.asked
        G = self.guise
        each, pads, after, turned = once(each, pads, after, turned)
        if len(each) < 4:
            return
        plan, pads, turned = G.from_game(plan), G.from_game(pads), turned * G.sign[0]  # as this player sees it
        thumb, pads = pads[0, :fixed], over_ground(pads, turned[:, :AHEAD])
        mine, same, pads = its_own(pads, own, fixed)
        if not self.teach and not self.free and mine.any():  # as it plays when it counts
            self._judge(each, after, mine, same)
        tried = each, pads, after * np.array([-1.0 if G.flip else 1.0] + [1.0] * (AFTER - 1), np.float32), mine, turned, thumb
        sure, self.block = float(np.clip(0.3 + each.max() - np.median(each), 0.3, 3.0)), at  # the more it matters there what one does
        self.heard[at] = tried, fixed, sure
        if drive == self.turns and self.teach:
            self.idle = 0 if self.coast is None else fixed  # so many decisions at its beginning were only waiting for the teacher
            self.plan, self.plan_at, self.sure, self.coast = plan, at, 0.2, None  # to go on with a plan is worth little to learn from: what was tried out at a moment is

    def _judge(self, worth, after, mine, same):
        """How good is what it means to do, against all that could be found out at this moment? 0: no better than its ideas in the mean, 1: as good as the best way there is. One line for each of its ideas (Player.thoughts: the first is its plan)"""
        low, high, gain = worth[mine].mean(), worth.max(), after[:, :, 4].max(1) > 0
        there = same.any(0)
        way = same.argmax(0)
        if high - low > 0.3:
            self.tally[there, 0] += ((worth[way] - low) / (high - low))[there].clip(-3, 1)
            self.tally[there, 1] += 1
        if gain.any():  # and where some way brings the game forward: does this one?
            self.tally[there, 2] += gain[way][there]
            self.tally[there, 3] += 1

    def made(self, now):
        """How far one went in this moment and how much of it toward what comes next: that tells who finds the way from who only runs"""
        old, self.was = self.was, now[:64].copy()
        self.idles = self.idles + 1 if old is not None and now[48] <= 0 and not now[42] and np.abs(now[32:35] - old[32:35]).max() < 0.01 else 0  # nothing is wanted and nothing moves: it is out and waits for the others
        self.still = self.still + 1 if old is not None and now[58] >= 0 and np.abs(now[32:35] - old[32:35]).max() < 0.01 else 0
        self.stood += now[42] > 0 or self.still > 30  # also when the game's own talk waits for a button: nothing has moved for three seconds
        if old is not None and old[48] > 0 and not (old[57] or old[42] or now[42] or now[7]):
            go, to = now[[32, 34]] - old[[32, 34]], old[[53, 55]] - old[[32, 34]]
            flat, far = np.hypot(*go), np.hypot(*to)
            if flat < 3.5 and far > 1:
                self.walked, self.toward = self.walked + flat, self.toward + go @ to / far

    def decide(self, idea):
        """-> what to press a tenth of a second from now, what the teacher says to it, how much it matters"""
        k, self.mine = self.t + 1 - self.plan_at, False
        if self.o["ended"]:
            return np.zeros(NP, np.float32), None, 0.0
        if self.t < self.shaken or self.spin > 0:
            self.spin -= 1
            return by_chance(self.luck, self.pend, self.t % 5 == 0), None, 0.0
        if self.teach and self.plan is not None and k < AHEAD:
            return (self.plan[k], self.plan[k], self.sure) if k >= self.idle else (self.plan[k], None, 0.0)
        if self.teach and self.coast is not None:
            return self.coast, None, 0.0
        self.mine = True
        return idea, None, 0.0

    def ask(self, do, copies, r, own):
        """Who holds the gamepad next, and what the teacher shall think about, if anything: the next moment, at which `do` will be pressed. own: ways of going on after it that the pupil has in mind"""
        if self.t >= self.until:
            shown = self.gate and self.turns == 1 and not self.teach and self.first is None and self.share > 0  # it has had its time and did not come through: now it is shown how
            was, self.teach, self.until, self.free = self.teach, shown or r.random() < self.share, self.t + int(r.integers(30, 100) if shown else r.integers(12, 80)), r.random() < 0.5 and not self.alone
            self.spin = int(r.integers(6, 16)) if not self.teach and not self.alone and r.random() < 0.25 else 0
            if was != self.teach:
                self.turns, self.plan, self.coast, self.step = self.turns + 1, None, None, None
        if not copies or self.musing or self.o["ended"] or self.t < self.shaken:  # no copies: nobody looks ahead, the body only lives
            return
        at, gone, k = self.t + 1, 0, self.t + 1 - self.plan_at
        if not self.teach:
            fixed, copies = [do], copies * 4 // 5  # more moments rather than more ways
        elif self.plan is None or k + FIXED > AHEAD:
            self.plan, self.coast = None, do
            fixed = [do] * FIXED
        elif k < 4:
            return
        else:
            fixed, gone = self.plan[k : k + FIXED], k if self.block == self.plan_at else 0
        self.musing, self.asked = time.time(), (at, len(fixed), self.turns if self.teach else 0, own)
        self.stage.think(copies, None, self.guise.to_game(np.stack(fixed)), gone, self.guise.to_game(own))


def sensed(P, small):
    """All that the player saw and felt at this moment, to be written down -> a function that waits for it to come from the card and gives it as numbers"""
    M, own, n = P.memo, P.eyes.own, P.n
    parts = {**{k: M[k] for k in ("body", "way", "yaw", "spot", "far", "feat", "map", "k", "writes", "entry", "stand")}, "last": P.told[0], "given": P.heeds, **{k: own[k] for k in ("tilt", "scale", "feet")}}
    flat = torch.cat([x.reshape(n, -1).float() for x in parts.values()], 1)  # all in one go: every single trip to the card and back costs time
    ctx = M["ctx"].float()
    most = ctx.abs().amax(-1, keepdim=True).clamp_min(1e-6)
    eyes = torch.cat([M["z"].float() * 10, ctx / most * 127], -1).round().clamp(-127, 127).to(torch.int8), torch.cat([M["place"].float(), most], -1).half()  # what its eyes made of the picture, so that the learner need not look again (yard/learn.py: looked)

    def come():
        at, all_, out = 0, flat.cpu().numpy(), dict(small=small.cpu().numpy(), seen=eyes[0].cpu().numpy(), lie=eyes[1].cpu().numpy())
        for k, x in parts.items():
            size = x[0].numel()
            out[k] = all_[:, at : at + size].reshape(x.shape).astype(dict(feat=np.int8, map=np.int64, k=np.int64, writes=bool, entry=np.float16).get(k, np.float32))
            at += size
        return out

    return come


class Crowd:
    def __init__(self, games, n, dev, eyes, card=0, seed=0, copies=24, share=0.7, hard=(0.0, 0.5), log=None, learn=True, loose=0.5, blind=False, lives=None, room=HOME, first=0, fast=False, much=0.0, told=None, by="pupil", sights="", shaken=1.0):
        """n bodies, each in one of the games (first: with which one to begin the round). lives: a list of (game, seed, hard) to be played once each, otherwise by chance and for ever. fast: see Player.
        much: how much of what must not matter differs from life to life. told: always (1, 0) to be told the goal, (0, 1) the next step, (0, 0) nothing.
        by: who plays instead of the pupil, to have something to compare it with: "forward" (runs on and jumps, without looking), "chance". shaken: in how many of the lives of a list the pad is pressed by chance at first"""
        self.n, self.copies, self.share, self.hard, self.learn, self.loose, self.blind, self.lives, self.much, self.told = n, copies, share, hard, learn, loose, blind, lives, much, told
        self.r, self.dev, self.games, self.shaken, self.enough = np.random.default_rng(seed), torch.device(dev), games, shaken, None  # enough(body): whether a life of the list has shown what it was to show
        self.dice = torch.Generator(device=self.dev).manual_seed(seed)
        self.brain = Brain()
        self.player, self.signs = Player(eyes, self.brain, n, dev, fast=fast), Signs(dev)
        self.hands, self.movers, self.writing = ThreadPoolExecutor(8), ThreadPoolExecutor(8), {}
        at = [(first + i) % len(games) for i in range(n)]
        self.bodies = list(self.hands.map(lambda i: Body(i, games[at[i]], card, log, room), range(n)))
        self.sights = Sights(sights) if sights else None  # a folder to write down what is seen, for the mind at home (yard/home.py)
        self.done, self.ticks, self.beat, self.blank, self.books, self.played, self.griefs = [], 0, 0, np.zeros((H, W, 4), np.uint8), [], {}, {}  # griefs: where the pupil came to grief of late in every game
        for b in self.bodies:
            b.leaves = time.time() + TURN * self.r.uniform(0.3, 1.3)
        self.rove = False  # the lives of a list are lived in their order, and not those of one game after the other: another game for a body after every life
        self.ways, self.names, self.by, self.spots = Ways(), {}, by, {}  # every name met so far, in numbers; who plays; how many places each game knows of
        self.cones = torch.eye(3, device=self.dev).repeat(n, 1, 1), torch.ones(n, 1, 1, 1, device=self.dev)
        self.turn_of = [[i for i in range(n) if i % ROUNDS == k] for k in range(ROUNDS)]
        self.turn_of = [t + t[:1] * (-(-n // ROUNDS) - len(t)) for t in self.turn_of if t]  # always as many
        self.turns, self.sent = [torch.tensor(t, device=self.dev) for t in self.turn_of], torch.zeros(n, NP).pin_memory()
        for f in (RUNS / "names").glob("*.pkl"):  # what the words net made of names in earlier rounds
            self.names.update(pickle.loads(f.read_bytes()))
        self.names_known = len(self.names)
        self.spent = np.zeros(3)  # seconds: seeing, deciding and writing down, waiting for the games
        self.reel = torch.zeros(n, H, W, 4, dtype=torch.uint8).pin_memory()  # the newest picture of every game
        self.film = self.reel.numpy()
        [self._start(b) for b in self.bodies]

    def load(self, path):
        return self.player.take(path)

    def _start(self, b):
        b.grief = b.gate = False
        life, before, luck, yes, alone = (int(self.r.integers(1 << 23)), float(self.r.uniform(*self.hard))), (), None, (4, 5), self.lives is None and self.r.random() < ALONE
        if self.lives is None:  # games may come and go while the learning goes on: every one gets its share of the bodies
            many, now = Counter(x.name for x in self.bodies), time.time()
            least = min(self.games, key=lambda g: (many[g], self.played.get(g, 0), self.r.random()))  # the one nobody has played for longest
            if b.name not in self.games or many[b.name] > many[least] + 1 or (many[b.name] > many[least] and now > b.leaves):
                b.leaves = now + TURN * self.r.uniform(0.7, 1.3)
                return self._move(b, least)
            self.played[b.name] = now
            dice, again = self.r.random(), self.griefs.get(b.name)
            if alone:
                pass
            elif dice < 0.2 and again:  # once more, and from shortly before a place where it came to grief
                *life, before, yes = again[self.r.integers(len(again))]
                luck, b.grief = int(self.r.integers(1 << 23)), True
            elif dice < 0.75 and (way := self.ways.pick(b.name, self.r, gate := dice < 0.65)):  # this life begins somewhere in the middle of a game, mostly some seconds before it came forward there: where one act opens the way a mistake costs the whole game, so that is practised most
                life, before, luck, b.gate = way[:2], way[2], int(self.r.integers(1 << 23)), gate
        else:
            mine = [x for x in self.lives if x[0] == b.name and not self.rove] or self.lives[:1]
            if not mine:
                b.state = "resting"
                return
            if mine[0][0] != b.name:
                return self._move(b, mine[0][0])
            self.lives.pop(next(i for i, x in enumerate(self.lives) if x is mine[0]))
            life, before = mine[0][1:3], mine[0][3] if len(mine[0]) > 3 else ()
        b.alone = alone
        b.start(*life, 0.0 if alone else self.share, self.much, self.lives is None and not alone, self.spots.get(b.name, 0) > 3, before, luck, yes)

    def _move(self, b, name):
        """Another game for this body: that takes ten seconds, and the others go on meanwhile"""
        b.name, b.state = name, "moving"
        b.moving = self.movers.submit(b.fresh, name)

    def _ready(self):
        """Lives that have been laid out by now begin."""
        for b in self.bodies:
            if b.state == "moving" and b.moving.done():
                try:
                    b.moving.result()
                    self._start(b)
                except Gone as e:
                    print("a game does not start:", b.name, e, flush=True)
                    self._move(b, b.name)
            if b.state == "loading":
                try:
                    if b.stage.begun():
                        b.begin(self.r, (0.1 if b.grief else 0.25 if b.gate else 0.5) if self.lives is None else self.shaken)
                        self.spots[b.name] = b.stage.card.get("spots", 0)
                        page = booklet(b.book, self.signs.read)
                        self.player.begin(b.i, *page)
                        if self.learn:
                            self.books.append((json.dumps(b.book), [x.half() if x.is_floating_point() else x for x in page]))
                        self.cones[0][b.i], self.cones[1][b.i] = (torch.from_numpy(b.guise.cone[0]).to(self.dev), b.guise.cone[1]) if b.guise.cone else (torch.eye(3, device=self.dev), 1.0)
                    elif time.time() - b.since > 120:
                        raise Gone(f"{b.name} {b.seed} does not begin")
                except Gone as e:
                    print("broke at the start of a life:", e, flush=True)
                    b.broke += 1
                    self._move(b, b.name)

    def tick(self):
        """A tenth of a second in every game that is ready. -> finished stretches for the learner"""
        clock = [time.time()]
        self._ready()
        B = [b for b in self.bodies if b.state == "living"]
        if not B:
            time.sleep(0.02)
            return []
        for b in self.bodies:
            np.copyto(self.film[b.i], b.stage.frame if b.state == "living" else self.blank)
        self.seen, rgb = self.film[..., :3] if self.learn and not self.sights else self.film[..., :3].copy(), self.reel.to(self.dev, non_blocking=True)[..., :3]  # whoever films it needs it for longer
        for b in B:
            b.seen = b.o["truth"].copy()
            b.seen[53:56] = onward(b.seen)
        was = {b.i: (b.guise.truth(b.seen), b.o["depth"][:, :: -1 if b.guise.flip else 1].copy(), b.pend) for b in B}
        raw = {b.i: b.o["truth"].copy() for b in B if self.learn and self.lives is None and b.watcher.on}
        was_raw = {b.i: (b.o["truth"].copy(), b.o["depth"].copy()) for b in B if self.player.t % EVERY == EVERY - 1} if self.sights else {}  # the player's next tick is this one
        was_names, stock = {b.i: b.stage.names() for b in B}, {b.i: b.stage.stock() for b in B}
        for b in B:
            if b.guise.flip:
                stock[b.i][:, 2] *= -1
        if not self.blind and self.by == "pupil":  # words are read aside, once a second and at the first moment
            for (b, life), page in self.signs.got(wait=False):
                if b.life == life and b.state == "living":
                    b.read = b.guise.page(page)
                    for line in b.read["lines"]:  # whole sentences are remembered: who said what, and where to
                        if len(line.split()) > 2:
                            b.notes.pop(line, None)
                            b.notes[line] = b.t
                    self._written(b)
            who = [b for b in B if self.beat % READ == 0 or b.t == 0]
            self.signs.look(rgb[[b.i for b in who]], [(b, b.life) for b in who], [b.guise.renamed for b in who])
        self.beat += 1
        given = np.zeros((self.n, 2, 4), np.float32)
        for b in B:
            given[b.i] = place_told(was[b.i][0], self.told or b.told)
        self.player.given[:] = torch.from_numpy(given).to(self.dev, non_blocking=True)
        for b in B:
            if not b.gone:
                b.path.append(b.guise.to_game(b.pend))
                b.stage.press(b.path[-1], aside=True)  # the games go on while the player thinks about what it has just seen
        small = F.avg_pool2d(rgb.permute(0, 3, 1, 2).float(), 2).permute(0, 2, 3, 1)
        if self.much:
            flip = torch.tensor([b.guise.flip for b in self.bodies]).to(self.dev, non_blocking=True)[:, None, None, None]
            small = torch.where(flip, small.flip(2), small)
            small = (torch.einsum("nhwc,ndc->nhwd", small / 255, self.cones[0]).clamp(0, 1) ** self.cones[1]) * 255
        small = small.round().clamp(0, 255).to(torch.uint8).contiguous()
        if self.by == "pupil":
            self.player.act(small * 0 if self.blind else small)
        out = []
        if self.by != "pupil":
            idea = np.stack([by_chance(self.r, b.pend, b.t % 5 == 0) if self.by == "chance" else np.array([0, 1, 0, 0, b.t % 6 < 3] + [0] * (NB - 1), np.float32) for b in [x if x.state == "living" else B[0] for x in self.bodies]])
        else:
            idea = self.player.decide(self.dice, torch.tensor([self.loose * (b.state == "living" and b.free or not self.learn) for b in self.bodies]))
            asks, turn = self.learn and self.beat % 2 == 0, self.turn_of[self.beat // 2 % len(self.turn_of)]  # the teacher is asked at every other moment; those who may ask now
            self.sent.copy_(idea, non_blocking=True)  # what is to be done is sent off first, then the card goes on thinking about what else could be tried
            there = torch.cuda.Event()
            there.record()
            felt, mine = sensed(self.player, small) if self.learn else None, self.player.thoughts(OWN, self.turns[self.beat // 2 % len(self.turns)]) if asks else None
            self._write()  # while the card thinks
            out = [s for b in B for s in self._cut(b, False)] if self.learn else []
            there.synchronize()
            idea = self.sent.numpy().copy()
        if was_raw and self.by == "pupil" and not self.blind:
            yaw, way = (self.player.memo[k].float().cpu().numpy() for k in ("yaw", "way"))
            for b in B:
                if not b.gone:
                    self.sights.keep(b, self.player.t, self.seen[b.i], way[b.i], yaw[b.i], *was_raw[b.i])
        if not self.learn and self.by == "pupil":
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
            if b.seen[48] > 0 and not (b.seen[42] or b.o["ended"]):
                b.views[int(b.teach)] += in_picture(b.seen), 1
            b.pend = do
            if b.i in raw and not b.gone:
                far = metres(depth, truth[29], truth[30])
                if b.watcher.watch(b, self.player, self.signs, truth, far, was_names[b.i], raw[b.i], far[:, :: -1 if b.guise.flip else 1]):
                    self._written(b)
            b.calls = named(truth, metres(depth, truth[29], truth[30]), was_names[b.i], stock[b.i]) if self.by == "pupil" and was_names[b.i] and truth[30] > 0 else []
            for _, name, _ in b.calls:
                if name not in self.names:
                    self.names[name] = meaning(self.signs.read([plain(name)])[0]).half().numpy()
                    if self.learn and len(self.names) >= self.names_known + 50:
                        self.names_known = len(self.names)
                        (RUNS / "names").mkdir(exist_ok=True)
                        (RUNS / "names" / f"{os.getpid()}.pkl").write_bytes(pickle.dumps(self.names))
            if not self.learn and b.calls:
                spots = self.player.find(b.i, np.stack([self.names[x] for _, x, _ in b.calls]))
                b.points[2] += sum(near(p, at) for p, (at, _, _) in zip(spots, b.calls)), len(b.calls)
            if self.learn:
                work.append((b, truth, depth, say, sure, do, press, b.teach))
        if self.learn:
            keep, mine = felt(), mine.cpu().numpy() if asks else None
            for b in B if asks else ():
                if not b.gone and b.i in turn:
                    try:
                        b.ask(b.pend, self.copies, self.r, mine[turn.index(b.i)])
                    except Gone as e:
                        print("a game broke:", b.name, b.seed, e, flush=True)
                        b.gone = True
        if self.by == "pupil":
            self.player.pressed([b.pend if b.state == "living" else np.zeros(NP, np.float32) for b in self.bodies], [b.state != "living" or b.mine for b in self.bodies])
        self.writing = {w[0].i: (*w, keep, w[0].t, w[0].calls, self.hands.submit(cv2.imencode, ".jpg", keep["small"][w[0].i][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])) for w in work}
        clock.append(time.time())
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
            if not b.gone:
                if b.o["gain"] > 0 and b.first is None and b.turns == 1 and not b.teach:
                    b.first = b.t
                b.deaths += int(b.o["died"])
                if self.learn and self.lives is None and not b.teach:
                    self._grief(b)
            apart = not b.gone and not b.o["same"]
            if not b.gone and (b.o["progress"] > b.far + 1e-3 or b.o["gain"] > 0):  # a step on the way counts as well: the soup is on the stove, though nobody has eaten yet
                b.far, b.came = max(b.far, float(b.o["progress"])), b.t
            last = b.gone or apart or b.over > 0 or self.learn and b.idles > 80 or b.t >= b.limit or b.alone and b.t - b.came > PATIENCE or self.enough is not None and self.enough(b)
            if self.learn:
                if last:
                    self._write(b.i)
                if last and not (b.gone or apart):  # what the last press led to
                    b.fate.append((b.o["gain"] > 0, b.o["hurt"] > 0, b.o["died"] > 0))
                out += self._cut(b, True) if last else []
            if last:
                self.done.append(dict(game=b.name, seed=b.seed, hard=round(b.hard, 2), end="broke" if b.gone else "apart" if apart else ["time", "lost", "won"][b.o["ended"]], progress=round(float(b.o["progress"]), 3), ticks=b.t, share=round(b.share, 2), deaths=b.deaths, alone=b.alone, gate=b.gate, first=b.first, helped=bool(b.watched or b.told[1]), after=b.before, views=b.views.tolist(), steer=round(float(b.toward / max(1, b.walked)), 3), toward=round(float(b.toward) / max(1, b.t) * 10, 3), walked=round(float(b.walked)), stood=b.stood / 10, hurt=round(b.hurts, 2), points=b.points.tolist(), **({} if self.learn else dict(trace=np.array(b.trace, np.float32)))))
                if b.gone:
                    b.broke += 1
                    self._move(b, b.name)
                else:
                    self._start(b)
        self.spent += np.diff([*clock, time.time()])
        return out

    def _grief(self, b):
        """The pupil died, or it has been where it is to do something for six seconds and has not done it, or it has come no nearer to anywhere for eight: such places it meets again (_start)"""
        t = b.o["truth"]
        off, step = np.linalg.norm(t[53:56] - t[32:35]) / max(0.1, t[40]), tuple(np.round(t[53:56], 1))
        there = t[48] > 0 and not t[42] and off < 3
        b.dawdled = b.dawdled + 1 if there and b.o["gain"] <= 0 else 0
        if step != b.step or off < b.least - 0.7 or b.o["gain"] > 0 or t[42] or t[48] <= 0:
            b.step, b.least, b.stuck = step, off, 0
        b.stuck += 1
        if (b.o["died"] > 0 or b.dawdled == 60 or b.stuck == 80) and len(b.path) > 100 and (not b.before or tuple(b.guise.yes) == b.before_yes):  # a talk is ended with the buttons it was ended with, or all that follows is another life
            back = int(self.r.integers(0, 50) if b.stuck == 80 else self.r.integers(15, 40) + b.dawdled)
            self.griefs.setdefault(b.name, deque(maxlen=30)).append((b.seed, b.hard, np.array(b.path[: len(b.path) - back], np.float32), b.guise.yes))

    def _written(self, b):
        """What the player can read has changed: the screen, or what somebody says to it"""
        page = beside(b.read, b.watcher.page if self.lives is None else None)
        if page:
            self.player.signs(b.i, page)
            b.pages.append((b.t, page))
            [b.named.setdefault(k, b.t) for k in page.get("hints") or ()]

    # ---- what the learner gets
    def _write(self, i=None):
        """What was lived through (by body i) is written down, one moment behind the play"""
        for j in [i] if i is not None else list(self.writing):
            if j in self.writing:
                self._keep(*self.writing.pop(j))

    def _keep(self, b, t, depth, say, sure, do, press, teach, k, now, calls, jpg):
        i, (cam, axes) = b.i, world_of(t)
        deep = metres(depth, t[29], t[30]) if t[30] > 0 else np.zeros((120, 160), np.float32)
        far = deep[4::8, 4::8]  # true metres along the view at the middle of every patch
        tan = np.tan(np.radians(t[28]) / 2)
        x, y = (np.arange(20) + 0.5) / 10 - 1, 1 - (np.arange(15) + 0.5) / 7.5
        ray = np.stack(np.broadcast_arrays(x[None] * tan * 4 / 3, y[:, None] * tan, 1.0), -1).reshape(-1, 3) @ axes
        true = cam + ray * np.minimum(far.reshape(-1, 1), 900)
        still = np.ones(PATCHES, bool)  # what is neither the player nor moves by itself
        things = t[112 : 112 + 16 * int(t[11])].reshape(-1, 16)
        for at, size in [(t[32:35], np.array([0.8, 1.2, 0.8]) * t[40]), *((x[2:5], x[8:11]) for x in things[np.linalg.norm(things[:, 5:8], axis=1) > 0.2])]:
            d, wide = np.abs(true - at - np.array([0, size[1] / 2, 0])), max(size[0], size[2]) / 2 + 0.1
            still &= ~((d[:, 0] < wide) & (d[:, 2] < wide) & (d[:, 1] < size[1] / 2 + 0.2))
        n = len(b.table)
        b.table.append((k["feat"][i], k["spot"][i], true[k["k"][i]].astype(np.float32), np.full(len(k["k"][i]), now, np.int32)))
        b.rows.append(dict(jpg=jpg.result()[1], seen=k["seen"][i].copy(), lie=k["lie"][i].copy(), body=k["body"][i].astype(np.float16), way=k["way"][i], yaw=k["yaw"][i], tilt=k["tilt"][i], scale=k["scale"][i], feet=k["feet"][i], map=k["map"][i].astype(np.int32), true=true.astype(np.float32), last=k["last"][i], press=press,
                           say=np.zeros(NP, np.float32) if say is None else np.asarray(say, np.float32), sure=0.0 if say is None else sure, do=np.asarray(do, np.float32), goal=t[50:53].copy(), next=t[53:56].copy(), want=float(t[48]), looking=float(t[57]), size=t[60:63].copy(), cam=t[16:29].copy(), speed=t[35:38].copy(), ground=float(t[39]), deep=far.clip(0, 60000).astype(np.float16), still=still, me=t[32:35].copy(), tall=float(t[40]), free=float(b.watcher.errand is None), front=axes[2][[0, 2]] / max(1e-6, np.linalg.norm(axes[2][[0, 2]])),
                           progress=float(t[3]), health=float(t[4]), teach=teach, given=k["given"][i], sight=in_sight(t, deep), calls=calls))
        b.fate.append((t[5] > 0, t[6] > 0, t[7] > 0))
        if k["writes"][i]:
            b.diary.append((now, k["entry"][i], k["stand"][i]))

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
        v, p, a, own, turned, _ = tried
        odd = np.where((a[:, -1, 4:7] > 0).any(-1))[0]
        gain = np.where((a[:, -1, 4] > 0) & ~own)[0]  # where the way can be opened one learns from several who did it what they had in common
        pick = list(dict.fromkeys([int(v.argmax()), *np.random.permutation(gain)[:5].tolist(), *np.random.permutation(odd)[:2].tolist(), *np.where(own)[0].tolist(), *np.random.permutation(len(v)).tolist()]))[:TRIES]
        pick = np.random.permutation(pick + np.random.choice(pick, TRIES - len(pick)).tolist())  # in no order that says anything
        p = p.copy()  # who dies presses nothing afterwards. What is tried must not say how it ended: what follows then is taken from a way that went on
        dead = a[:, :, 6] > 0
        alive = np.where(~dead[:, -1])[0]
        for j in np.where(dead[:, -1] & ~own)[0]:
            s = SEG * (int(dead[j].argmax()) + 1)
            p[j, s:] = p[np.random.choice(alive), s:] if len(alive) else p[j, s - 1]
        f, w = row["front"], a[pick, :, :3]
        way = np.stack([-f[1] * w[..., 0] + f[0] * w[..., 2], f[0] * w[..., 0] + f[1] * w[..., 2], w[..., 1], a[pick, :, 3]], -1) / row["tall"]
        return np.clip(np.round(p[pick] * 100), -127, 127).astype(np.int8), np.concatenate([way, a[pick, :, 8:9], turned[pick, SEG::SEG, None]], -1).astype(np.float16), a[pick, :, 4:8].astype(np.float16), v[pick].astype(np.float16), own[pick]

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
        aim, sure, at_try, tries = aim_of(torch.from_numpy(f("say"))).numpy(), f("sure"), [], []  # at_try: when the teacher was asked, from when on one was free to choose (-1: something else was done by then), how many decisions stood before that
        for ask, (tried, fixed, much) in b.heard.items():
            t = ask + fixed - 1  # what is chosen here is the first that was free in all of those tries: every one of them has a say in what is good here, by what came of it
            so = lo <= t < hi and all(b.rows[ask + j] is not None and np.abs(b.rows[ask + j]["press"] - tried[5][j]).max() < 0.02 for j in range(fixed))  # unless something else was pressed on the way there
            if so:
                aim[t - lo], sure[t - lo] = advice(tried[0], over_ground(tried[1][:, fixed], -np.median(tried[4][:, fixed - 1]))), much  # against the way the picture looks when it is chosen
            if lo <= ask < hi:
                at_try.append((ask - lo, t - lo if so else -1, fixed)), tries.append(self._tries(tried, b.rows[ask]))
        tries = [np.stack(x) for x in zip(*tries)]
        felt = np.stack([np.concatenate([np.array(b.fate[max(0, t - LATELY + 1) : t + 1], np.float32).max(0), [b.rows[t]["health"], b.rows[t]["progress"]]]) for t in range(lo, hi)])
        # what was read: pages of words, each word kept once
        pages = [(max(0, t - lo), g) for j, (t, g) in enumerate(b.pages) if t < hi and (j + 1 == len(b.pages) or b.pages[j + 1][0] > lo)]
        hint, hints = {}, np.full((max(1, len(pages)), NB), -1, np.int16)  # what the screen said that a button does just then
        for j, (_, g) in enumerate(pages):
            for k, v in (g.get("hints") or {}).items():
                hints[j, k] = hint.setdefault(v.tobytes(), (len(hint), v))[0]
        word, page, line, on = {}, np.full(T, -1, np.int16), np.full((max(1, len(pages)), SIGNS), -1, np.int16), np.zeros((max(1, len(pages)), SIGNS, 4), np.float16)
        for j, (t, g) in enumerate(pages):
            page[t:] = j
            on[j, : len(g["at"])] = g["at"]
            for q, key in enumerate(g["keys"]):
                line[j, q] = word.setdefault(key, (len(word), g["vec"][q]))[0]
        call, calls = {}, np.full((T, NAMED, 3), -1, np.int16)  # what is in sight: which patch, which name, what it does to one
        for j, r in enumerate(R):
            for q, (at_, name, does) in enumerate(r["calls"]):
                calls[j, q] = at_, call.setdefault(name, len(call)), does
        read = dict(named=np.array([k for k, t in b.named.items() if t < hi], np.int64), hint=np.stack([v for _, v in hint.values()]) if hint else np.zeros((0, WORDS), np.float16), hint_line=hints, calls=calls, names=list(call), called=np.stack([self.names[x] for x in call]) if call else np.zeros((0, WORDS), np.float16), sign=np.stack([v for _, v in word.values()]) if word else np.zeros((0, WORDS), np.float16), sign_line=line, sign_at=on, page=page)
        page_ = [e for e in b.diary if e[0] < hi][-PAGES:]
        read.update(diary=np.stack([e[1] for e in page_]) if page_ else np.zeros((0, 2, self.brain.d), np.float16), diary_at=np.array([e[2] for e in page_], np.float32).reshape(-1, 5), diary_t=np.array([e[0] for e in page_], np.int64))
        return dict(onward=True, overland=True, seen=torch.from_numpy(f("seen", np.int8)), lie=f("lie", np.float16), trail=self.player.digest(b.i, lo, hi), game=b.name, about=json.dumps(b.book), flip=b.guise.flip, seed=b.seed, hard=b.hard, start=lo, first=lo == 0, burn=b.sent + BURN - lo if b.sent else 0, before=R[0]["jpg"] if lo == 0 else b.rows[lo - 1]["jpg"], jpg=[r["jpg"] for r in R],
                    body=f("body", np.float16), fore=fore, fore_known=far.astype(np.float32), tried=np.array(at_try, np.int64).reshape(-1, 3), tries=tries, aim=aim.astype(np.float16), sure=sure, map=at, feat=look(0), spot=look(1), tspot=look(2), when=look(3), **{k: f(k) for k in ("way", "yaw", "tilt", "scale", "feet", "last", "press", "do", "goal", "next", "want", "looking", "size", "cam", "speed", "ground", "me", "tall", "front", "free", "progress", "health", "teach", "given")}, still=f("still", bool), deep=f("deep", np.float16), sight=f("sight", np.int64), felt=felt.astype(np.float32), **read, true=f("true", np.float16 if np.abs(R[0]["true"]).max() < 2000 else np.float32))

    def close(self):
        for b in self.bodies:
            b.stage.close()
