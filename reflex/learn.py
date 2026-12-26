"""Practice: thousands of lives at once, paid only for steps forward on the way the coach wrote down.

A few lives are the player's own best ones lived once more: the same presses from the same power-on. What it did right
once by luck it learns from there, and plays on by itself where that life had come to.

One process per card. Each plays its own fleet, all share one network. While the games compute their next moments the
card learns from the round before, so neither waits for the other."""
import argparse
import copy
import itertools
import json
import os
import shutil
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from reflex.fleet import LONGEST, shares
from reflex.games import game
from reflex.net import NAMES, Grown, Reflex
from reflex.sense import Judge
from reflex.warm import PARTS, Warmer
from reflex.words import Words

ROOT = Path(__file__).resolve().parents[1]
LOOK, AHEAD, NEXT, STEPS, STARS = 8, 6, 3, 128, 120  # how many steps on may be left out; how many are expected; STEPS: more than any way can have
SCOUT = 1.6  # scouts are sent to steps that not even one in five makes
SURE, LOST = 0.3, 3.0  # a step that three of four fresh tries make once they come there (-log of their share); one that hardly one in twenty makes
RARE = 6.0  # so much a moment counts in which he goes over from one star to the next: there are few of them
POINTS = 40  # a whole game is worth so many points of its own score
DEED = 50  # so many decisions he stays with an errand that he gave himself
WARM = 40  # so many decisions of a life lived again are seen before it goes on by itself: its memory needs them
OVER = 60  # who comes from the star before does not start where the others start: for him there is a second way to star k, number OVER + k
GAPS = np.array([0, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, LONGEST])  # so long before a success, in decisions


def mark(x):
    """By this a life is known again"""
    return x["star"], x["save"], x["seed"], x["idle"], len(x["pads"])


class Way:
    """Where every life stands on its way to its star, by the judge's word alone."""

    def __init__(self, n):
        self.at, self.since, self.age, self.star = (np.zeros(n, np.int64) for _ in range(4))
        self.seen, self.left, self.back, self.lost = np.full(n, -1), np.ones(n, bool), np.zeros(n, np.int64), np.zeros(n, np.int64)
        self.far, self.top = np.zeros(n, np.int64), np.zeros(n, np.int64)
        self.load([])

    def load(self, ladders):
        """[{"steps": ids in order, "over": ids that mean the life is lost, "save": the game's own save that this way begins with, "after": the way that
        left this save behind}, ...], one for each star"""
        none, self.stars = dict(steps=[], over=[], wrong=[], whole=False), len(ladders)
        rows = [none | x for x in ladders] + [none] * (OVER - len(ladders)) + [none | self.second(ladders, k) for k in range(len(ladders))]
        shape = len(rows), STEPS
        self.saves, self.after = [x.get("save") for x in rows], [x.get("after", -1) for x in rows]
        self.number = np.array([x.get("number", 0) for x in rows])  # how many stars that save holds; for the examiner
        self.known = np.array([len(x["steps"]) for x in rows])
        self.many = np.array([len(x["steps"]) if x["whole"] else 999 for x in rows])  # the end of the known way is not the goal
        self.own = np.array([x.get("own", len(x["steps"])) for x in rows])  # how many steps belong to this way alone
        self.end = np.where(np.arange(len(rows)) < OVER, self.many, self.own)  # a second way has done its duty where it is one with the first
        self.steps, self.prior, self.wall = np.full(shape, -2), np.full(shape, -9), np.full((len(rows), STEPS + 1), STEPS)
        self.over, self.wrong, self.keys = np.zeros((len(rows), NAMES), bool), np.zeros((len(rows), NAMES), bool), []
        for k, x in enumerate(rows):
            steps = x["steps"]
            self.steps[k, :len(steps)] = steps
            self.over[k, x["over"]] = self.wrong[k, x["wrong"]] = True
            for p in reversed(range(len(steps))):  # up to where somebody at this step may come at most: no step that must be made can be left out
                self.wall[k, p] = p if steps[p] in x.get("must", []) else self.wall[k, p + 1]
            # the second time to hold something is another step than the first: somebody comes to it only if he was at a step between the two
            self.prior[k, :len(steps)] = [max((i for i in range(j) if steps[i] == y), default=-9) for j, y in enumerate(steps)]
            keys = [y + NAMES * (steps[:j].count(y) + 64 * k) for j, y in enumerate(steps)]
            self.keys.append(keys if k < OVER else keys[:self.own[k]] + self.keys[k - OVER][len(self.keys[k - OVER]) - len(steps) + self.own[k]:])

    @staticmethod
    def second(ladders, k):
        """The way to star k for somebody who has just taken the star before: over a bridge of a few places onto the first way, to where the two ways part"""
        x = ladders[k]
        if x.get("after", -1) < 0 or not x["steps"]:
            return {}
        was, new, bridge = ladders[x["after"]]["steps"], x["steps"], x.get("bridge", [])
        here = was.index(was[-1])  # where he stands; he came through it before on his way
        part = next((j for j in range(here, -1, -1) if was[j] in new), None)
        join = 0 if part is None else new.index(was[part]) + (part == here)
        # out of habit he goes for the old star again: then he is wrong at the first place behind the one where he stands; what he has just come from is not
        return x | dict(steps=bridge + new[join:], own=min(len(bridge) + 3, len(bridge) + len(new) - join), wrong=[y for y in was[here + 1:-AHEAD] if y not in new + bridge + was[-AHEAD:]])

    def carry(self, ladders):
        """A new way while lives go on: each stands behind the last place it has passed that is on the new way too"""
        old, at, top, star = self.keys, self.at.copy(), self.top.copy(), self.star.copy()
        self.load(ladders)
        for i in range(len(at)):
            place = {y: k for k, y in enumerate(self.keys[min(star[i], len(self.keys) - 1)])}
            behind = lambda k: max((place[y] + 1 for y in old[star[i]][:k] if y in place), default=0)
            self.star[i] = min(star[i], len(self.steps) - 1)
            self.at[i], self.top[i] = behind(at[i]), behind(top[i])
        self.seen[:], self.left[:], self.back[:], self.far[:], self.lost[:] = -1, True, 0, 0, 0

    def begin(self, i, star):
        """The lives i set out for a star: from power-on, or (OVER and more) from where the star before was taken"""
        self.at[i] = self.top[i] = self.since[i] = self.age[i] = self.back[i] = self.lost[i] = self.far[i] = 0
        self.star[i], self.seen[i], self.left[i] = star, -1, True

    def goal(self, i):
        return np.maximum(self.steps[self.star[i], np.minimum(self.at[i], STEPS - 1)], 0)

    def expect(self, i):
        """The names of the place where each life is and of the next ones"""
        return self.steps[self.star[i, None], np.minimum(np.maximum(self.at[i, None] + np.arange(-1, NEXT), 0), STEPS - 1)]

    def judge(self, i, name):
        """The judge has named the situations of the lives i (-1: does not know). -> steps gained that it never had before, lost for good.
        Who dies and finds himself at an earlier place goes on from there; ground won back is not paid again."""
        steps, p, row = self.steps[self.star[i]], self.at[i], np.arange(len(i))
        still = (p > 0) & (steps[row, np.maximum(p - 1, 0)] == name) & ~self.left[i]
        self.left[i] |= (name >= 0) & ~((p > 0) & (steps[row, np.maximum(p - 1, 0)] == name))
        # a place that he passes a second time counts as such only right after what lies between: whoever climbs the hill once more without
        # the star has not begun the way to the next star
        prior = self.prior[self.star[i]]
        near, skip = np.minimum(p[:, None] + np.arange(AHEAD), STEPS - 1), np.arange(AHEAD)
        before = prior[row[:, None], near]
        wall = self.wall[self.star[i], np.minimum(p, STEPS)][:, None]
        ahead = (steps[row[:, None], near] == name[:, None]) & ((before < 0) | (p[:, None] >= before + 2) & (skip < 2)) & (near <= wall)
        hit = ahead.any(1) & (name >= 0) & ~still
        to = np.where(hit, p + ahead.argmax(1), -1)
        sure = hit & ((self.seen[i] == to) | (self.wall[self.star[i], to] == to))  # two looks in a row; one is enough for what cannot be left out, or a short moment would end the way
        self.seen[i] = np.where(sure, -1, to)
        gain = np.where(sure, to + 1 - p, 0)
        # further on than it should be, and that four looks in a row: a place on the way was not recognised; it goes on from here
        beyond = (steps == name[:, None]) & (prior < 0) & (np.arange(STEPS) >= p[:, None] + AHEAD) & (np.arange(STEPS) <= wall) & (name >= 0)[:, None]
        self.far[i] = np.where(beyond.any(1), self.far[i] + 1, 0)
        jump = self.far[i] >= 4
        gain = np.where(jump, 1, gain)
        self.at[i] = np.where(jump, beyond.argmax(1) + 1, self.at[i] + gain)
        self.far[i[jump]] = 0
        sure |= jump
        self.left[i[sure]], self.since[i[sure]] = False, 0
        behind = (steps == name[:, None]) & (name >= 0)[:, None]
        last = np.where(behind.any(1), STEPS - 1 - behind[:, ::-1].argmax(1), STEPS)
        self.back[i] = np.where(name < 0, self.back[i], np.where(last < p - 2, self.back[i] + 1, 0))
        again = (self.back[i] >= 4) & ~sure
        self.at[i[again]], self.since[i[again]], self.back[i[again]], self.left[i[again]] = last[again] + 1, 0, 0, False
        gain = np.minimum(gain, np.maximum(self.at[i] - self.top[i], 0))
        self.top[i] = np.maximum(self.top[i], self.at[i])
        bad = self.over[self.star[i], np.maximum(name, 0)] | self.wrong[self.star[i], np.maximum(name, 0)] & (self.at[i] < self.own[self.star[i]] - 2)
        self.lost[i] = np.where((name >= 0) & bad, self.lost[i] + 1, 0)
        return gain, self.lost[i] >= 2


class Card:
    def __init__(self, rank, a):
        self.rank, self.a, self.dev = rank, a, f"cuda:{a.cards[rank]}"
        torch.cuda.set_device(self.dev)
        torch.manual_seed(a.seed * 100 + rank)
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        self.home, self.pad = Path(a.home), game(a.game).pad
        self.rng = np.random.default_rng(a.seed * 100 + rank)
        n, m = a.games, a.games // a.groups
        drive, boot, play = shares(rank, len(a.cards), a.cores, a.first)
        os.sched_setaffinity(0, drive)
        self.fleet = game(a.game).fleet(n, f"/dev/shm/reflex_{a.name}_{rank}", groups=a.groups, seed=a.seed * 100 + rank, wide=len(play), boot=boot, play=play,
                                        store=f"/dev/shm/reflex_{a.name}_store")
        self.rgb = torch.from_numpy(np.asarray(self.fleet.rgb))
        self.net = self.make().to(self.dev, memory_format=torch.channels_last)
        # his voice learns beside the hands, at a pace of its own
        self.params, voice = list(self.net.parameters()), list(self.net.voice.parameters()) if a.voice else []
        self.main = len(self.params) - len(voice)
        self.opt = torch.optim.Adam(self.params[:self.main], a.rate, eps=1e-5, fused=True)
        self.tongue = torch.optim.Adam(voice, 1e-3, eps=1e-5, fused=True) if voice else None
        self.rounds, self.played, self.scale, self.waited, self.known, self.need, self.moved = 0, 0, 1.0, 0.0, {}, {}, a.kl
        self.common, self.tries = np.zeros(STARS, np.int64), [deque(maxlen=80) for _ in range(STARS)]  # how many steps of each way most lives manage; the last whole tries
        self.spent = np.zeros(STARS, np.int64)  # how many decisions of practice went into each star
        if (self.home / "last.pt").exists():
            s = torch.load(self.home / "last.pt", map_location=self.dev, weights_only=True)
            self.net.load_state_dict(s["net"], strict=not a.voice), self.opt.load_state_dict(s["opt"])
            if a.voice and s.get("tongue"):
                self.tongue.load_state_dict(s["tongue"])
            self.rounds, self.played = s["rounds"], s["played"] * s.get("cards", 2) // len(a.cards)
            self.known, self.need = s.get("odds", {}), s.get("need", {})
            self.common[:len(s["common"])] = s["common"]
            self.spent[:] = np.array(s.get("spent", self.spent)) // len(a.cards)
        self.slow = [p.detach().clone() for p in self.params]  # the mean of the last minutes' networks: steadier hands than any single one; it sits the exams
        self.over = 0.0  # how much of this shift is over
        # the network that last mastered a star: wherever it was sure of a step the hands are held to it, or practice on the next star would undo this one
        self.master, self.sure, self.able, self.mastered = None, set(), np.zeros((1, STEPS), bool), set()
        if (self.home / "master.pt").exists():
            s = torch.load(self.home / "master.pt", map_location=self.dev, weights_only=True)
            self.master = copy.deepcopy(self.net).requires_grad_(False)
            self.master.load_state_dict(s["net"], strict=not a.voice), self.master.load_state_dict(s.get("slow", {}), strict=False)
            self.sure, self.mastered = {y for y, x in s["need"].items() if x < 0.7}, set(s.get("mastered", []))  # more than half of its tries
        for p in self.params:  # the grown body has parts that rest here
            p.grad = torch.zeros_like(p)
        self.hands = sum(p.numel() for p in self.params[:self.main])
        self.judge, self.way = Judge(self.home, self.dev), Way(n)
        self.warm = Warmer(n, NAMES, self.dev)
        if (self.home / "warm.pt").exists():
            self.warm.net.load_state_dict(torch.load(self.home / "warm.pt", map_location=self.dev, weights_only=True))
        self.on, self.fresh = np.zeros(n, bool), np.ones(n, bool)
        self.log, self.length = np.zeros((n, LONGEST), np.uint32), np.zeros(n, np.int64)
        self.when, self.birth = [{} for _ in range(n)], [{} for _ in range(n)]  # at which decision a life came to which place; what its game began with
        self.best, self.tops, self.bar = [], [], np.ones(STARS)  # the best lives so far, and for each star; how many steps of its way only one life in fifteen has behind it
        self.next, self.saved, self.owned = np.zeros(n, np.int64), [None] * n, np.zeros(n, np.int64)  # which star a life goes for, with which save, and (for the log) how many it has
        self.born = np.zeros(n, np.int64)  # at which decision the way to its present star began
        self.whole, self.gifts, self.tasks, self.fails = deque(maxlen=48), deque(maxlen=16), {}, {}
        self.crossings = [deque(maxlen=64) for _ in range(STARS)]  # lives up to the moment in which they set out on this second way
        self.news, self.pool, self.first = [], deque(maxlen=512), {}  # whole tries since the last talk, of all cards lately; how often a step is made from where others failed
        if (self.home / "best.pt").exists():
            self.best = torch.load(self.home / "best.pt", weights_only=False)
        if (self.home / "whole.pt").exists():
            self.pool.extend(torch.load(self.home / "whole.pt", weights_only=False))
        for x in self.best + list(self.pool):
            if x["star"] >= OVER:
                self.crossings[x["star"]].append(x | dict(pads=x["pads"][:x["born"]], when={}))
        self.script, self.since, self.until = np.zeros((n, LONGEST), np.uint32), np.zeros(n, np.int64), np.zeros(n, np.int64)  # lives lived again
        self.had, self.skip, self.past = np.full(n, -1), np.zeros(n, np.int64), {}  # how far it had come; how much of it the game plays unseen; the life itself
        # who tries a step again: which one, from how far away; and for every step from every distance how often that succeeds, and tries
        self.trial, self.odds, self.grace = {}, defaultdict(lambda: np.stack([np.full(len(GAPS) - 1, 0.5), np.zeros(len(GAPS) - 1)])), np.zeros(n, np.int64)
        self.odds.update({y: np.array(x) for y, x in self.known.items()})
        self.aim, self.share_of = np.full(n, STEPS), np.ones(1)  # behind which step a try stops; how much of the time each star gets
        self.levels = np.zeros((n, 64), bool)
        self.fleet.slot["late"] = self.rng.integers(2, size=n)
        self.memory, self.lore = torch.zeros(n, self.net.size, device=self.dev), torch.zeros(n, self.net.size, device=self.dev)
        T, parts, (h, w) = a.span, len(self.pad.sizes), self.rgb.shape[1:3]
        self.last = torch.zeros(n, parts, dtype=torch.long, device=self.dev)
        self.rolls = [dict(rgb=torch.zeros(T + 2, n, h, w, 3, dtype=torch.uint8, device=self.dev), memory=torch.zeros(n, self.net.size, device=self.dev),
                           act=torch.zeros(T + 1, n, parts, dtype=torch.long, device=self.dev), last=torch.zeros(T + 1, n, parts, dtype=torch.long, device=self.dev),
                           goal=torch.zeros(T + 1, n, dtype=torch.long, device=self.dev), clock=torch.zeros(T + 1, n, 2, device=self.dev),
                           was=torch.zeros(T + 1, n, sum(self.pad.sizes), device=self.dev),
                           told=torch.zeros(T + 1, n, dtype=torch.long, device=self.dev),
                           **{k: torch.zeros(T + 1, n, device=self.dev) for k in ("logp", "value", "pay", "end", "on", "first", "again", "hold", "heat", "live", "pick")}) for _ in range(2)]
        for roll in self.rolls if a.lent else []:
            roll["parts"] = torch.zeros(T + 2, n, PARTS, 384, dtype=torch.half, device=self.dev)
        self.nerves = self.body(a.senses, finds=True).to(self.dev, memory_format=torch.channels_last).requires_grad_(False).eval() if a.senses else None
        self.nerve, self.felt = torch.zeros(n, self.net.size, device=self.dev), torch.zeros(5, device=self.dev)
        self.likes, self.sense = torch.tensor([-0.1, 0.1, 0.05, 0.1, -0.2], device=self.dev), torch.compile(self._feel)  # hurt, a step forward, something small and good, a foe struck, a life lost
        # Habit keeps the player from finding what is new: he goes where it has always paid. Where he never gets through, a few lives are played by the body as it
        # came out of its school. Nothing is learned from its pads as such; but a life in which it finds the way is a life of his own, to be lived again and practised
        self.youth = self.body(a.scouts, finds=True).to(self.dev, memory_format=torch.channels_last).requires_grad_(False).eval() if a.scouts else None
        # In a game that nobody explains to him he tries deeds, not movements of the thumb: every few seconds he gives himself an errand (take: egg), mostly about
        # something he sees, and does it with what he can. The score teaches him which errand helps when, and to do it better
        self.deeds, self.deed, self.due = slice(1 + POINTS, 1 + POINTS + a.deeds), np.ones(n, np.int64), np.zeros(n, np.int64)
        self.did, self.redo = (np.ones((n if a.deeds else 1, LONGEST), np.int16) for _ in range(2))  # the errands of each life, moment by moment; those of a life lived again
        self.chose, self.helped = np.zeros(NAMES, np.int64), np.zeros(NAMES, np.int64)  # how often each errand was chosen; at how many steps forward he was on it
        for roll in self.rolls if a.deeds else []:
            roll["sight"] = torch.zeros(T + 1, n, a.deeds, device=self.dev)
        self.agree = np.zeros(2)
        self.alone, self.silent = np.zeros(n, bool), []  # lives in which nobody tells him where to go; what became of them
        self.alone[:int(n * a.silent) if a.voice and not a.deeds else 0] = True
        self.alone = self.alone.reshape(a.groups, -1, order="F").reshape(-1)  # in every group as many, its first
        self.scout, self.young, self.guess = np.zeros(n, bool), torch.zeros(n, self.net.size, device=self.dev), torch.compile(self._young)
        for m in self.fleet.groups if a.scouts else []:
            self.scout[m.stop - a.many:m.stop] = True
        self.errand, self.scouted = {}, defaultdict(lambda: [0, 0])  # which step a scout looks for; of each step how often it was found, and in how many tries
        self.see = torch.compile(self._choose)
        self.back = torch.compile(self._loss)
        self.ended, self.found, self.stats, self.dull, self.most, self.reviewed = [], [], {}, 0.0, 1, 0
        self.ladder_time = 0
        self.refresh()
        torch.cuda.cudart().cudaHostRegister(self.fleet.map.ctypes.data, self.fleet.map.nbytes, 0)  # last: with this done the card now and then refuses to load a network

    def make(self):
        """A network from nothing; or the body from our own games, new born (--grown zero) or as it came out of its school (--grown RUN)"""
        a = self.a
        if not a.grown:
            return Reflex(self.pad, a.wide)
        self.words = Words("cpu")
        return self.body(a.grown, lent=a.lent, finds=a.wishes or a.deeds > 0, voice=a.voice > 0)

    def body(self, run, **parts):
        """The body as it came out of its school, with the words of this pad; run "zero": new born"""
        net = Grown(self.pad, self.words.say([self.pad.meant.get(b, "") for b in range(14)]), **parts)
        if run != "zero":
            path = ROOT / "runs/lab/reflex" / run
            net.body.load_state_dict(torch.load(path if path.suffix == ".pt" else path / "last.pt", map_location="cpu", weights_only=True)["net"], strict=False)
        return net

    def name(self):
        """Tells a body that knows words what the situations are called"""
        path = self.home / "names.json"
        if self.a.grown and path.exists():
            names, wishes = json.loads(path.read_text()), self.home / "wishes.json"
            wishes = json.loads(wishes.read_text())[:len(names)] if wishes.exists() else []
            for net, told in ((self.net, self.net.finds), (self.master, self.net.finds), (self.nerves, True), (self.youth, True)):
                if net is not None:
                    said = [(n, w) for n, w in itertools.zip_longest(names, wishes if told else [], fillvalue="")]
                    net.names[:len(names)] = self.words.say([w or f"go: {n.replace('_', ' ')}" for n, w in said]).to(self.dev)
                    if net.finds:
                        net.things[:len(names)] = self.words.say([w.partition(": ")[2] for _, w in said]).to(self.dev)

    # ---------------------------------------------------------------- playing
    @torch.no_grad()
    def _choose(self, now, before, told, last, memory, clock, lore, heat, alone, pick, *parts):
        sight, chance = None, 0.0
        with torch.autocast("cuda", torch.bfloat16):
            seen = self.net.see(now, before, *parts)
            if self.a.deeds:
                sight = 3 * self.net.sight(seen, self.net.things[self.deeds]).float()
                says = (self.net.say(seen, memory)[:, self.deeds] + sight).log_softmax(-1)
                goal = torch.where(pick, self.deeds.start + (says - torch.empty_like(says).exponential_().log()).argmax(-1), told)
                chance = says.gather(1, (goal - self.deeds.start).clamp(min=0)[:, None])[:, 0] * pick
            else:
                goal = torch.where(alone, self.net.say(seen, memory).argmax(-1), told) if self.a.voice else told
            logits, memory = self.net.step(seen, goal, last, memory)
            value = self.net.value(memory, told if self.a.deeds else goal, clock)  # what the moment is worth before he chooses, or no choice would ever be better than another
            # what the master would do who is told: from that he who is told nothing learns too
            was, lore = self.master.step(self.master.see(now, before, *parts), told, last, lore) if self.master is not None else (logits, lore)
        logits = logits.float() / heat[:, None]
        act = self.pad.draw(logits)
        logp, _, _ = self.pad.weigh(logits, act, last)
        return act, logp + chance, value.float() * self.scale_t, memory.float(), was.float(), lore.float(), goal, sight

    @torch.no_grad()
    def _young(self, now, before, goal, last, memory):
        with torch.autocast("cuda", torch.bfloat16):
            logits, memory = self.youth.step(self.youth.see(now, before), goal, last, memory)
        return self.pad.draw(logits.float()), memory.float()

    def refresh(self):
        self.judge.refresh()
        path = self.home / "ladder.json"
        new = torch.zeros(1, device=self.dev)
        if path.exists() and path.stat().st_mtime_ns != self.ladder_time:
            self.ladder_time = path.stat().st_mtime_ns
            old = [[int(y) for y in row if y >= 0] for row in self.way.steps]
            self.way.carry(json.loads(path.read_text())["stars"])
            self.adopt(old)
            self.name()
            for star, row in enumerate(self.way.steps):  # how far the last tries came was counted in steps of the old way
                if star >= len(old) or old[star] != [int(y) for y in row if y >= 0]:
                    self.tries[star].clear()
                    self.common[star] = 0
            self.hold_on()
            self.plan()
            self.trial, self.errand = {}, {}  # the steps have other numbers now
            for q in range(self.a.games):
                self.warm.forget(q)
            new += 1
        dist.all_reduce(new)
        if new and not self.a.grown:  # the cards may have seen the new way at different moments
            dist.broadcast(self.net.goal.weight.data, 0)

    def hold_on(self):
        """At which steps of which way the hands are held to the master"""
        self.able = np.zeros((len(self.way.keys), STEPS), bool)
        for k, keys in enumerate(self.way.keys):
            self.able[k, :len(keys)] = [y in self.sure for y in keys]

    def crown(self):
        """He is sure of one star more, and of all those before: the network as it is now becomes the master"""
        good = {star for star in range(len(self.way.keys)) if len(self.tries[star]) >= 60 and np.mean([x[3] for x in self.tries[star]]) > 0.6}
        if not good > self.mastered:
            return
        self.mastered, self.sure = good, {y for star in good for y in self.way.keys[star] if self.need.get(y, 1.0) < 0.7}
        self.master = self.master or copy.deepcopy(self.net).requires_grad_(False)
        self.master.load_state_dict(self.net.state_dict())
        self.master.load_state_dict({k: x for (k, _), x in zip(self.net.named_parameters(), self.slow)}, strict=False)
        self.lore.copy_(self.memory)  # its own memory of the lives that go on: that of the player comes nearest
        self.hold_on()
        if self.rank == 0:
            self.keep("master.pt")

    @torch.no_grad()
    def adopt(self, old):
        """A name new on the way means at first what the player strove for there until now, or it would stand there without a goal"""
        for was, row in zip(old, self.way.steps):
            goals, before = self.net.goal.weight if not self.a.grown else None, None
            for y in (int(y) for y in row if y >= 0):
                if y in was:
                    before = y
                elif before is not None and goals is not None and was.index(before) + 1 < len(was):
                    goals[y] = goals[was[was.index(before) + 1]]

    @torch.no_grad()
    def turn(self, g, t, roll, k):
        """One moment for the games of group g: see, judge, choose, press."""
        a, f, way = self.a, self.fleet, self.way
        m = f.groups[g]
        i = np.arange(m.start, m.stop)
        start = time.perf_counter()
        for q in f.wait(g):
            self.hung(q)
        self.waited += time.perf_counter() - start
        now = self.rgb[m].to(self.dev, non_blocking=True)
        level = f.slot["level"][m]
        self.levels[i, np.clip(level, 0, 63)] |= self.on[m]
        on, first = self.on[m].copy(), self.fresh[m].copy()
        pay, end = np.zeros(len(i), np.float32), ~on
        way.since[i] += on
        way.age[i] += on
        s = slice((t + k * a.span) % LOOK, None, LOOK)
        every = self.judge.tokens(now) if a.lent else None
        name, guess, new, tokens = self.judge.look(now[s], torch.from_numpy(way.expect(i[s])).to(self.dev), every[s] if a.lent else None)
        name = np.where(on[s], name.cpu().numpy(), -1)
        if a.score:
            done = np.rint(f.done(m)[s] * POINTS).astype(int)
            name = np.where(on[s] & (done > 0), done, -1)  # how much of the game is done
        was = way.at[i[s]].copy()
        gain, lost = way.judge(i[s], name)
        gain, lost = gain * on[s], lost & on[s]
        pay[s] += self.warmer(i[s], on[s], was, tokens)
        for j in np.flatnonzero(gain):
            q = i[s][j]
            self.when[q].setdefault(way.keys[way.star[q]][way.at[q] - 1], int(self.length[q]))
            if self.length[q] > self.until[q]:
                self.due[q] = 0  # that is done: what next?
                self.helped[self.deed[q]] += 1
        pay[s] += gain - (lost & (way.star[i[s]] >= OVER))
        won = (way.top[i] >= way.many[way.star[i]]) & on
        pay += won * 2.0
        for j in np.flatnonzero(won):
            won[j] = not self.onward(i[j])
        cut = on & ~won & (way.top[i] > self.aim[i])  # it stops here, but its life would have gone on
        gone = won | cut | (on & ((way.since[i] > a.patience) | (way.age[i] >= LONGEST - 2)))
        gone[s] |= lost
        if self.judge.head is not None or a.collect:
            self.note(i[s], on[s], name, gain, guess, new, tokens, now[s])
        for j in np.flatnonzero(gone):
            q = i[j]
            if q in self.errand:
                k, key = self.errand.pop(q)
                self.scouted[key][0] += int(way.top[q] > k)
                self.scouted[key][1] += 1
            elif q in self.trial:
                k, key, b = self.trial.pop(q)
                odds, tries = self.odds[key] if b >= 0 else self.first.setdefault(key, np.array([[0.5], [0.0]]))
                tries[b] += 1
                odds[b] += ((way.top[q] > k) - odds[b]) / min(tries[b] + 1, 40)
            elif self.until[q] == self.born[q] and self.alone[q]:
                self.silent.append((int(way.star[q]), bool(won[j])))
            elif self.until[q] == self.born[q] and not self.scout[q]:  # a whole try, from the beginning of its way
                self.finish(q, won[j])
            if (n := int(f.slot["stars"][q])) > max(self.owned[q], self.most):  # for the examiner alone: the first life with so many stars
                self.most = n
                torch.save(dict(save=self.saved[q], late=int(f.slot["late"][q]), pads=self.log[q, :self.length[q]].copy(), star=int(way.star[q]), when=dict(self.when[q]), **self.birth[q]), self.home / f"stars_{n}_{time.time_ns()}.pt")
            self.warm.forget(q) if won[j] or cut[j] else self.warm.close(q)
            self.remember(q)
            self.rise(q)
            self.on[q] = False
        end |= gone
        # games whose picture is ready begin a new life
        ready = (f.slot["ready"][m] == 1) & ~self.on[m] & ~f.again[m]
        new_life = i[ready & ~gone]
        clock = np.stack([way.since[i] / a.patience, way.age[i] / LONGEST], -1).astype(np.float32)
        T = lambda x: torch.from_numpy(x).to(self.dev, non_blocking=True)
        live = on & ~gone
        starts = T(first & live)
        roll["rgb"][t + 1, m] = now
        before, parts = torch.where(starts[:, None, None, None], now, roll["rgb"][t, m]), ()
        if a.lent:
            roll["parts"][t + 1, m] = parts = every[:, 5:].half()
            parts = parts, torch.where(starts[:, None, None], parts, roll["parts"][t, m])
        at = self.length[i]
        again, alone = live & (at < self.until[i]), live & (at == self.until[i]) & (at > 0)
        pick, goal = np.zeros(len(i), bool), way.goal(i)
        if a.deeds:
            back = self.redo[i, np.minimum(at, LONGEST - 1)]  # who lives a life again has the errands of then, and stays with the last one for a while
            pick = live & np.where(again, (back != self.redo[i, np.maximum(at - 1, 0)]) | (at == 0), (at >= self.due[i]) & ~alone)
            goal = np.where(again, back, self.deed[i])  # the errand until now
            clock[:, 1] = np.clip((self.due[i] - at) / DEED, 0, 1)
        goal, clock = T(goal), T(clock)
        fade = (~starts).float()
        last = self.last[m] * (~starts).long()[:, None]
        memory = self.memory[m] * fade[:, None]
        if t == 0:
            roll["memory"][m] = memory
        # where most tries succeed the hands are steady, where they fail he tries about, and wildly where nobody ever gets through
        heat = T(np.array([self.a.steady if x < SURE else 1.5 if x > LOST else 1.0 for x in (self.need.get(y, 1.0) for y in self.step(i))], np.float32))
        act, logp, value, after, was, lore, own_goal, sight = self.see(now, before, goal, last, memory, clock, self.lore[m] * fade[:, None], heat, T(self.alone[i]), T(pick & ~again), *parts)
        if self.youth is not None:
            some = slice(m.stop - a.many, m.stop)
            young, self.young[some] = self.guess(now[-a.many:], before[-a.many:], goal[-a.many:], last[-a.many:], self.young[some] * fade[-a.many:, None])
            act = torch.cat([act[:-a.many], young])
        own = ~self.scout[i]  # what he did himself: from this alone he learns
        way.since[i[alone]] = a.patience - self.grace[i[alone]]  # from here on it plays by itself, and not for long if nothing comes of it
        if again.any():
            act = torch.where(T(again)[:, None], T(self.pad.unpack(self.script[i, np.minimum(at, LONGEST - 1)])).to(act.dtype), act)
        pay += self.feel(m, now, before, goal, last, starts) * live
        self.memory[m], self.last[m], self.lore[m] = after, act, lore
        hold = live & ~again & own & self.able[way.star[i], np.minimum(way.at[i], STEPS - 1)]
        for key, x in dict(act=act, last=last, goal=own_goal, told=goal, live=T(live & own), clock=clock, logp=logp, value=value, first=starts, on=T((live & ~again & own) * np.where((way.star[i] >= OVER) & (way.at[i] < way.own[way.star[i]]), RARE, 1.0)), again=T(again & own & (at >= self.since[i])),
                           was=was, hold=T(hold), heat=heat).items():
            roll[key][t, m] = x.to(roll[key].dtype)
        roll["pay"][t, m], roll["end"][t, m] = T(pay) + a.gamma * value * T(cut.astype(np.float32)), T(end.astype(np.float32))
        press = act.cpu().numpy() * live[:, None]
        if a.deeds:
            self.deed[i] = np.where(live, np.where(again, back, own_goal.cpu().numpy()), 1)
            self.due[i] = np.where(pick, at + DEED, np.where(alone, at + DEED // 2, self.due[i]))
            self.did[i, np.minimum(at, LONGEST - 1)] = self.deed[i]
            self.chose += np.bincount(self.deed[i[pick & ~again]], minlength=NAMES)
            roll["pick"][t, m], roll["sight"][t, m] = T(pick.astype(np.float32)), sight
            roll["goal"][t, m] = T(self.deed[i])
        if a.voice and not a.deeds and t % 8 == 0:  # those who are told nothing: how often do they tell themselves what they would be told?
            mine = (self.alone[i] & live & ~again).nonzero()[0]
            self.agree += [int((own_goal == goal).cpu().numpy()[mine].sum()), len(mine)]
        self.log[i, np.minimum(at, LONGEST - 1)] = self.pad.pack(press)
        self.length[i] += live
        self.fresh[i[live]] = False
        if len(new_life):
            self.on[new_life] = self.fresh[new_life] = True
            self.length[new_life], self.levels[new_life], self.deed[new_life], self.due[new_life] = 0, False, 1, 0
            self.born[new_life[self.skip[new_life] == 0]] = 0
            for q in new_life:
                self.when[q], self.birth[q] = {}, {k: int(f.slot[k][q]) for k in ("seed", "idle")}
            way.begin(new_life, self.next[new_life])
            self.owned[new_life] = way.number[way.star[new_life]]
            if self.rounds == self.first_round:  # or all first lives would end together
                way.since[new_life] = self.rng.integers(a.patience, size=len(new_life))
            for q in new_life[self.skip[new_life] > 0]:
                press[q - m.start] = self.resume(q)
        # a new life sees its first picture before it presses anything
        f.go(g, press, who=self.on[m])
        self.played += int(live.sum())
        self.spent += np.bincount(way.star[i[live]], minlength=STARS)

    def feel(self, m, now, before, goal, last, starts):
        """Pay for what just happened, by the senses of a childhood (--senses): pain, a blow that landed, something good. They are frozen, with a memory of their own"""
        if self.nerves is None:
            return 0.0
        felt, self.nerve[m] = self.sense(now, before, goal, last, self.nerve[m] * (~starts)[:, None])
        self.felt = 0.999 * self.felt + 0.001 * felt.mean(0)
        return (felt @ self.likes).cpu().numpy()

    @torch.no_grad()
    def _feel(self, now, before, goal, last, memory):
        with torch.autocast("cuda", torch.bfloat16):
            _, memory = self.nerves.step(self.nerves.see(now, before), goal, last, memory)
            h = self.nerves.body.settle(memory)
            felt = torch.cat([self.nerves.body.feel(h)[:, :1], self.nerves.body.notice(h)], -1)
        return felt.float().sigmoid(), memory.float()

    def hung(self, q):
        """The game itself hung in this life and was started again, with a blank save. The life is kept, to look for the mistake"""
        folder = self.home / "hung"
        folder.mkdir(exist_ok=True)
        torch.save(dict(star=int(self.way.star[q]), save=self.saved[q], late=int(self.fleet.slot["late"][q]), pads=self.log[q, :self.length[q]].copy(), **self.birth[q]), folder / f"{time.time_ns()}.pt")
        self.warm.forget(q)
        self.trial.pop(q, None), self.errand.pop(q, None)
        self.on[q], self.until[q], self.had[q], self.skip[q], self.aim[q], self.next[q], self.saved[q] = False, 0, -1, 0, STEPS, 0, None

    def finish(self, q, won):
        self.ended.append((int(self.way.star[q]), int(self.way.top[q]), int(self.way.age[q]), bool(won), self.levels[q].copy(), int(self.fleet.slot["stars"][q] - self.owned[q])))

    def onward(self, q):
        """This life has its star and has saved it. The game's own save is kept for the coach, and now and then a whole life goes on to the next star. -> does it?"""
        way, r = self.way, self.rng
        star, folder = int(way.star[q]) % OVER, self.home / "saves/new"
        if self.fleet.saved(q) and star not in way.after and len(list(folder.glob(f"{star}_*"))) < 4:
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.fleet.saved(q), folder / f"{star}_{self.rank}_{q}.bin")
        then = [OVER + k for k, before in enumerate(way.after[:OVER]) if before == star and way.known[OVER + k]]
        if self.until[q] != self.born[q] or q in self.trial or self.scout[q] or not then or r.random() < 0.5 or way.age[q] > LONGEST // 2:
            return False
        self.finish(q, True) if not self.alone[q] else self.silent.append((int(way.star[q]), True))
        self.remember(q)
        self.warm.forget(q)
        age, new = way.age[q], then[r.integers(len(then))]
        way.begin(q, new)
        self.crossings[new].append(self.life(q, born=int(self.length[q]), when={}))
        self.owned[q] = self.fleet.slot["stars"][q]
        way.age[q], self.until[q], self.since[q], self.grace[q], self.had[q], self.born[q] = age, self.length[q], self.length[q], self.a.patience, -1, self.length[q]
        return True

    def step(self, i):
        """Which step each of the lives i has to make now"""
        keys = self.way.keys
        return [keys[s][k] if k < len(keys[s]) else -1 for s, k in zip(self.way.star[i], self.way.at[i])]

    def warmer(self, i, on, was, tokens):
        """What the lives i have got warmer or colder since the last look, each at the step it is to make now and has never made before"""
        way, time = self.way, self.length[i]
        for q, t, at, before in zip(i[on], time[on], way.at[i[on]], was[on]):
            if at != before:
                self.warm.close(q, t if at > before else None)
        goal, need = way.goal(i), np.array([self.need.get(y, 1.0) for y in self.step(i)])
        warm, before = self.warm.feel(i, tokens[:, 5:], goal, time, np.clip(0.05 + need, 0, 0.5) * on), self.warm.last[i]
        self.warm.last[i] = np.where(on & (time > self.until[i]) & (way.at[i] == way.top[i]), warm, np.nan)
        return np.nan_to_num(self.a.warm * (self.a.gamma ** LOOK * self.warm.last[i] - before)).astype(np.float32)

    def life(self, q, **more):
        """All that it takes to live this life again"""
        s = self.fleet.slot[q]
        return dict(star=int(self.way.star[q]), save=self.saved[q], born=int(self.born[q]), seed=int(s["seed"]), idle=int(s["idle"]), late=int(s["late"]), when=dict(self.when[q]), pads=self.log[q, :self.length[q]].copy()) | (dict(deeds=self.did[q, :self.length[q]].copy()) if self.a.deeds else {}) | more

    def remember(self, q):
        """A life is over: is it one of the best, further than most come?"""
        place = {y: k for k, y in enumerate(self.way.keys[self.way.star[q]])}
        far = max((k for y, k in ((y, place.get(y, -1)) for y in self.when[q])), default=-1)
        if self.until[q] == self.born[q] and not self.scout[q] and not self.alone[q] and self.way.top[q] <= self.aim[q] and self.length[q] > self.born[q] + 50:  # whole tries for the coach's eyes
            self.whole.append(self.life(q, far=far))
            self.news.append(self.whole[-1])
        if far >= max(self.common[self.way.star[q]], self.way.star[q] < OVER) and far > self.had[q]:
            self.best.append(self.life(q))

    def came(self, x):
        """The places of the way, as it is written now, to which a life came, and when"""
        place = {y: k for k, y in enumerate(self.way.keys[min(x["star"], len(self.way.steps) - 1)])}
        return sorted((place[y], t) for y, t in x["when"].items() if y in place)

    def worth(self, x):
        """How far a life came, when, and when it left the part that most lives manage"""
        came = self.came(x)
        if not came:
            return None
        since = max((t for k, t in came if k < self.common[x["star"]]), default=x.get("born", 0))
        return came[-1][0], came[-1][1], since

    def rise(self, q):
        """Slot q begins a new life, now and then one of the best lived again"""
        f, r = self.fleet, self.rng
        self.until[q], self.had[q], self.skip[q], self.aim[q] = 0, -1, 0, STEPS
        star, warm, relive = r.choice(len(self.share_of), p=self.share_of / self.share_of.sum()), WARM, self.tasks and r.random() < self.a.relive
        lost = [y for y in self.fails if self.need.get(y[1], 1.0) > SCOUT] if self.scout[q] else []
        if relive or star >= OVER or lost:
            open_ = [rows for k, rows in enumerate(self.tops) if rows and rows[0]["far"] + 1 < self.way.end[k]]
            if lost and not (open_ and r.random() < 0.5):  # a scout goes on where the player hardly ever gets through
                k, y = lost[r.integers(len(lost))]
                x, t = self.fails[k, y][r.integers(len(self.fails[k, y]))]
                until = since = min(t + int(r.integers(30)), len(x["pads"]) - 1)
                self.errand[q], self.grace[q] = (k, y), self.a.patience // 2
            elif not relive and not self.scout[q]:  # a whole try from where the star before was taken
                x = self.crossings[star][r.integers(len(self.crossings[star]))]
                until = since = x["born"]
                self.grace[q] = self.a.patience
            elif open_ and (self.scout[q] or r.random() < 0.3):  # nobody has come to the end yet: on from where the best have come to
                rows = open_[r.integers(len(open_))]
                x = rows[min(int(r.exponential(8)), len(rows) - 1)]
                k, until, since = self.worth(x)
                self.grace[q] = self.a.patience // 2
                if self.scout[q] and k + 1 < len(self.way.keys[x["star"]]):
                    self.errand[q] = k + 1, self.way.keys[x["star"]][k + 1]
            elif self.fails and r.random() < 0.3:  # where another try failed lately, from the moment of its last success; its mistakes are not copied
                steps = list(self.fails)
                need = np.array([0.02 + self.lack(y) for _, y in steps]) ** 2
                k, y = steps[r.choice(len(steps), p=self.fair(need, [y for _, y in steps]))]
                x, t = self.fails[k, y][r.integers(len(self.fails[k, y]))]
                until = since = min(t + int(r.integers(30)), len(x["pads"]) - 1)
                self.trial[q], self.grace[q] = (k, y, -1), self.a.patience // 3
            else:  # a step is tried again, most often one at which most lives fail, and from where it is neither sure nor hopeless; what is mastered only now and then, lest it be forgotten
                if not self.draws:
                    tasks = list(self.tasks)
                    odds = np.array([self.odds[y][0][b] for _, y, b in tasks])
                    want = (odds * (1 - odds) ** 2 + 0.01) * np.array([0.1 + self.lack(y) for _, y, _ in tasks]) ** 2  # the hard passage most of the time
                    self.draws = [tasks[j] for j in r.choice(len(tasks), 64, p=self.fair(want, [y for _, y, _ in tasks]))]
                k, y, b = self.draws.pop()
                if (k, y, 0) in self.tasks and r.random() < 0.3:  # now and then it only watches how it once succeeded, up to the end
                    b, warm = 0, 2 * WARM + 16
                x, start, at, since = self.tasks[k, y, b][r.integers(len(self.tasks[k, y, b]))]
                until = max(at - int(r.integers(GAPS[b], GAPS[b + 1])), start)
                self.trial[q], self.grace[q] = (k, y, b), min(at - until + 100, self.a.patience)
            if self.scout[q] or self.alone[q]:  # how he fares says nothing about the player who is told
                self.trial.pop(q, None)
            if q in self.trial and (self.trial[q][0] < self.common[x["star"]] or r.random() < 0.75):
                self.aim[q] = self.trial[q][0]  # made is made: it stops there, and the next try begins
            self.until[q], self.since[q], self.past[q], self.skip[q] = until, since, x, max(until - warm, 0)
            self.had[q] = max((k for k, t in self.came(x) if t <= until), default=-1)
            self.script[q, :until] = x["pads"][:until]
            if self.a.deeds:
                self.redo[q, :until] = x["deeds"][:until] if "deeds" in x else 1
            self.next[q], self.saved[q], self.born[q] = x["star"], x["save"], x.get("born", 0)
            f.restart(q, self.path(x["save"]), seed=x["seed"], idle=x["idle"], late=x["late"], script=self.pad.unpack(x["pads"][:self.skip[q] - 1]) if self.skip[q] else None)
            return
        self.next[q], self.saved[q] = star, self.way.saves[star]
        f.restart(q, self.path(self.saved[q]), late=r.integers(2))

    def fair(self, want, steps):
        """The chances of steps to be practised: each star gets its share, however many steps its way has"""
        star = np.array(steps) // NAMES // 64
        want = want * self.share_of[star] / np.maximum(np.bincount(star, want, len(self.share_of)), 1e-9)[star]
        return want / want.sum()

    def lack(self, y):
        """How much a step wants practice: what one of three manages as much as what nobody does, or the newest step would take all the time and what went well be lost"""
        return min(self.need.get(y, 1.0), 1.0)

    def path(self, save):
        return self.home / save if save else None

    def resume(self, q):
        """A life lived again begins where the game has come to unseen, with all that is known about it. -> the pad that leads to the first picture"""
        x, at, way = self.past[q], self.skip[q], self.way
        self.length[q], self.log[q, :at], self.when[q] = at, x["pads"][:at], {y: t for y, t in x["when"].items() if t <= at}
        if self.a.deeds:
            self.did[q, :at] = self.redo[q, :at]
        way.star[q], way.age[q] = x["star"], at
        way.at[q] = way.top[q] = max((k + 1 for k, t in self.came(x) if t <= at), default=0)
        return self.pad.unpack(x["pads"][at - 1])

    def plan(self):
        """Which steps can be tried again, from how far before each, and in which of the best lives"""
        self.tasks, self.draws, self.best = defaultdict(list), [], [x for x in self.best if self.worth(x)]
        self.fails = defaultdict(list)
        for x in self.pool:
            k, t = max(self.came(x), default=(-1, x.get("born", 0)))
            if x["star"] < len(self.way.keys) and k + 1 < self.way.known[x["star"]] and 0 < t < LONGEST - 40:
                self.fails[k + 1, self.way.keys[x["star"]][k + 1]].append((x, t))
        self.tops = [[x for x in self.best if x["star"] == star] for star in range(len(self.way.steps))]
        # the stars come one after the other: the first that he is not sure of gets most of the time, each one behind it a third of that
        done = [np.mean([x[3] if star < OVER else x[1] >= self.way.own[star] for x in rows]) if len(rows) > 8 else 0.0 for star, rows in enumerate(self.tries[:len(self.way.steps)])]
        depth = lambda star: 0 if star < 0 else depth(self.way.after[star]) + (done[star] < 0.6)
        self.share_of = np.array([(1.1 - d) * 0.35 ** depth(self.way.after[star]) * (known > 0 and (star < OVER or len(self.crossings[star]) > 0)) for star, (d, known) in enumerate(zip(done, self.way.known))])
        if not self.share_of.any():  # nobody has given a way yet: all begin at the beginning
            self.share_of[0] = 1
        for x in self.best:
            x["far"], _, since = self.worth(x)
            start = x.get("born", 0)
            for k, t in self.came(x):
                if (k or start) and start < t < LONGEST:
                    for b in np.flatnonzero(GAPS[:-1] <= t - start):
                        self.tasks[k, self.way.keys[x["star"]][k], int(b)].append((x, start, t, min(start, since)))
                    start = t

    def share(self, lives):
        """All cards agree on how far most lives come and which were the best: for each star the furthest, among those the quickest."""
        if self.rank == 0:  # lives in which the coach found something new
            for path in sorted((self.home / "gifts").glob("*.pt")):
                self.gifts.append(torch.load(path, weights_only=False))
                path.unlink()
        rows = [None] * dist.get_world_size()
        dist.all_gather_object(rows, self.news[-64:])
        self.pool.extend(sum(rows, []))
        self.news = []
        path = self.home / "review.pt"
        if self.rank == 0 and path.exists() and path.stat().st_mtime_ns != self.reviewed:  # the places of the best lives, as today's eye sees them
            self.reviewed, new = path.stat().st_mtime_ns, torch.load(path, weights_only=False)
            for x in self.best:
                x["when"] = new.get(mark(x), x["when"])
        dist.all_gather_object(rows, self.best + list(self.gifts))
        for star, keys in enumerate(self.way.keys):
            here = self.on & (self.way.star == star)
            if here.any():
                self.bar[star] = max(1, np.quantile(self.way.top[here], 0.93))
            new = [x for x in lives if x[0] == star]
            if self.rounds > self.first_round + 100:  # the first to end after a start are those that got nowhere
                self.tries[star].extend(new)
            at = np.array([x[1] for x in self.tries[star]])
            if not new or len(at) < 24:
                continue
            self.common[star] = min(max((k for k in range(1, STEPS) if (at >= k).mean() > 0.5), default=0), max(len(keys) - 2, 0))  # the last steps are always practised
            # what each step costs: a whole way is as good as the product of its steps, so the weakest one counts most
            came = [len(at)] + [int((at > k).sum()) for k in range(len(keys))]
            for k, y in enumerate(keys[:self.way.own[star]]):
                if came[k] > 2:
                    self.need[y] = 0.5 * self.need.get(y, 1.0) - 0.5 * float(np.log(max(came[k + 1] / came[k], 0.02)))
        best, seen = [], set()
        for x in sum(rows, []):
            if x["star"] >= len(self.way.keys):
                continue
            key, w = mark(x), self.worth(x)
            if w and key not in seen:
                seen.add(key)
                best.append((-w[0], w[1] - w[2], len(best), x))
        self.crown()
        self.best, same, chosen = [], Counter(), set()
        # some of them the quickest, the rest any, drawn anew each time: many different successes teach more than one success in many copies
        for star in range(len(self.way.keys)):
            own, start = [b for b in best if b[3]["star"] == star], len(self.best)
            for rows, many in ((sorted(own), 48), (sorted(own, key=lambda b: (b[0], hash((b[3]["seed"], len(b[3]["pads"]), self.rounds)) % 9973)), 192)):
                for _, _, j, x in rows:
                    if j not in chosen and same[star, x["seed"], x["idle"]] < 8 and len(self.best) - start < many:
                        same[star, x["seed"], x["idle"]] += 1
                        chosen.add(j)
                        self.best.append(x)
        self.plan()
        if self.rank == 0:
            torch.save(self.best, self.home / "best.tmp")
            os.replace(self.home / "best.tmp", self.home / "best.pt")
        if self.rank == 0 and self.whole:
            torch.save(list(self.whole), self.home / "whole.tmp")
            os.replace(self.home / "whole.tmp", self.home / "whole.pt")

    def note(self, i, on, name, gain, guess, new, tokens, rgb):
        """Moments worth showing to the coach: those that paid, the newest looking one of this handful, and what is seen beyond the last place he knows."""
        want = [(j, "paid") for j in np.flatnonzero(gain) if self.rng.random() < self.a.audit]
        ahead = np.flatnonzero(on & (self.way.top[i] >= self.bar[self.way.star[i]]) & (self.way.since[i] > 5))
        if len(ahead):
            want.append((int(self.rng.choice(ahead)), "front"))
        over = np.flatnonzero(on & (self.way.star[i] >= OVER) & (self.way.at[i] < self.way.own[self.way.star[i]]))  # on the way over from one star to the next
        if len(over):
            want.append((int(self.rng.choice(over)), "cross"))
        new = new.float().cpu().numpy() * on
        j = int(new.argmax())
        if new[j] > max(self.a.news, self.dull):
            want.append((j, "new"))
        if self.judge.want is not None:
            guess = np.where(on, guess.cpu().numpy(), 0)
            rare = np.flatnonzero(self.judge.want[guess])
            want += [(int(j), "rare") for j in self.rng.permutation(rare)[:2]]
            name = np.where(name < 0, guess, name)
        if self.rng.random() < 0.01 and on.any():
            want.append((int(self.rng.choice(np.flatnonzero(on))), "any"))
        for j, why in want[:7]:
            q = i[j]
            s = self.fleet.slot[q]
            self.found.append(dict(why=why, run=self.a.name, name=int(name[j]), new=float(new[j]), star=int(self.way.star[q]), save=self.saved[q], at=int(self.way.at[q]),
                                   seed=int(s["seed"]), idle=int(s["idle"]), late=int(s["late"]), born=int(self.born[q]), pads=self.log[q, :self.length[q]].copy(),
                                   rgb=rgb[j].cpu().numpy(), tokens=tokens[j].half().cpu().numpy(), when=dict(self.when[q]),
                                   truth=self.fleet.truth(q)))
        fresh = sorted(x["new"] for x in self.found if x["why"] == "new")
        self.dull = fresh[-24] if len(fresh) >= 24 else 0.0

    # ---------------------------------------------------------------- learning
    def _loss(self, rgb, first, goal, told, live, last, memory, clock, act, logp0, adv, ret, on, value0, again, was, hold, heat, pick, sight=None, parts=None):
        T, n = first.shape
        now = rgb[1:]
        before = torch.where(first[..., None, None, None] > 0, now, rgb[:-1])
        with torch.autocast("cuda", torch.bfloat16):
            lent = () if parts is None else (parts[1:].flatten(0, 1), torch.where(first[..., None, None] > 0, parts[1:], parts[:-1]).flatten(0, 1))
            seen = self.net.see(now.flatten(0, 1), before.flatten(0, 1), *lent).view(T, n, -1)
            outs, mems, begun = [], [], []
            for t in range(T):
                memory = memory * (1 - first[t, :, None])
                begun.append(memory)
                logits, memory = self.net.step(seen[t], goal[t], last[t], memory)
                outs.append(logits.float()), mems.append(memory)
            says = self.net.say(seen.flatten(0, 1), torch.cat(begun)) if self.a.voice else None
            value = self.net.value(torch.cat(mems), (told if self.a.deeds else goal).flatten(), clock.flatten(0, 1)).float()
        heat = heat.flatten()
        outs, was = torch.cat(outs) / heat[:, None], was.flatten(0, 1) / heat[:, None]
        logp, far, spread = self.pad.weigh(outs, act.flatten(0, 1), last.flatten(0, 1))
        strays = 0.0
        if self.a.deeds:  # which errand he gave himself is a choice like that of the thumb; without a reason he picks among the things he sees
            says, pick = (says[:, self.deeds] + sight.flatten(0, 1)).log_softmax(-1), pick.flatten()
            logp = logp + pick * says.gather(1, (goal.flatten() - self.deeds.start).clamp(min=0)[:, None])[:, 0] * (goal.flatten() >= self.deeds.start)
            strays = pick * (says.exp() * (says - sight.flatten(0, 1).log_softmax(-1))).sum(-1)
        drift = sum((q.softmax(-1) * (q.log_softmax(-1) - p.log_softmax(-1))).sum(-1) for p, q in zip(self.pad.split(outs), self.pad.split(was))) * hold.flatten()
        on, adv, ret, value0 = on.flatten(), adv.flatten(), ret.flatten(), value0.flatten()
        total = on.sum().clamp(min=1)
        ratio = (logp - logp0.flatten()).exp()
        gain = torch.minimum(ratio * adv, ratio.clamp(1 - self.a.clip, 1 + self.a.clip) * adv)
        miss = torch.maximum((value - ret) ** 2, (value0 + (value - value0).clamp(-0.5, 0.5) - ret) ** 2)
        loss = ((-gain + 0.5 * 0.5 * miss + self.a.idle * (torch.where(heat < 1, 0.25, 1.0) * far.sum(-1) + strays)) * on - self.a.copy * logp * again.flatten() + self.a.hold * drift).sum() / total
        right = loss.new_zeros(())
        if self.a.deeds:
            right = (strays * on).sum() / (pick * on).sum().clamp(min=1)
        elif self.a.voice:
            # most of the time the next place is the one it was a moment ago, and to say so is no art: what counts are the seconds in which it changes
            new = torch.cat([torch.zeros_like(first[:1]), ((told[1:] != told[:-1]) & (first[1:] == 0)).float()])
            new = F.max_pool1d(F.pad(new.T[:, None], (7, 0)), 8, 1)[:, 0].T
            near = (live * new).flatten()
            weight = live.flatten() * (1 + 15 * new.flatten())
            loss = loss + self.a.voice * (F.cross_entropy(says, told.flatten(), reduction="none") * weight).sum() / weight.sum().clamp(min=1)
            right = ((says.argmax(-1) == told.flatten()) * near).sum() / near.sum().clamp(min=1)
        with torch.no_grad():
            kl = (((ratio - 1) - (logp - logp0.flatten())) * on).sum() / total
            var = 1 - ((ret - value) ** 2 * on).sum() / (((ret - (ret * on).sum() / total) ** 2) * on).sum().clamp(min=1e-6)
        return loss, torch.stack([kl, var, (spread[:, 0] * on).sum() / total, (spread[:, 1:].sum(-1) * on).sum() / total,
                                (far.sum(-1) * on).sum() / total, drift.sum() / hold.sum().clamp(min=1), right])

    def learn(self, roll, bootstrap):
        """Goes over one round of play twice; yields between pieces so that the games never wait."""
        a, T, n = self.a, self.a.span, self.a.games
        value = torch.cat([roll["value"][:T], bootstrap[None]])
        adv = torch.zeros(T + 1, n, device=self.dev)
        for t in reversed(range(T)):
            go = 1 - roll["end"][t + 1]
            delta = roll["pay"][t + 1] + a.gamma * go * value[t + 1] - value[t]
            adv[t] = delta + a.gamma * a.lam * go * adv[t + 1]
        adv, on = adv[:T], roll["on"][:T]
        ret = adv + value[:T]
        # one scale for the returns of all cards
        x = torch.stack([(ret ** 2 * on).sum(), on.sum(), (adv * on).sum(), (adv ** 2 * on).sum(), torch.tensor(float(self.way.many.min() < 999 or len(self.way.keys[0]) > 0), device=self.dev)])
        dist.all_reduce(x)
        if not x[4]:  # nobody has told him yet what he is to do: from play that is never paid he would only forget what he can
            return
        x[1].clamp_(min=1)
        self.scale = max(0.3, float((0.99 * self.scale ** 2 + 0.01 * (x[0] / x[1]).item()) ** 0.5)) if self.rounds > 20 else max(0.3, float((x[0] / x[1]) ** 0.5))
        mean = x[2] / x[1]
        std = (x[3] / x[1] - mean ** 2).clamp(min=1e-8).sqrt()
        adv = (adv - mean) / (std + 0.02)
        ret, value0 = ret / self.scale, value[:T] / self.scale
        size, sums = n // a.pieces, []
        for _ in range(a.epochs):
            order = torch.randperm(n, device=self.dev)
            for step in range(a.steps):
                for p in range(a.pieces // a.steps):
                    c = order[(step * a.pieces // a.steps + p) * size:][:size]
                    loss, stat = self.back(roll["rgb"][:T + 1, c], roll["first"][:T, c], roll["goal"][:T, c], roll["told"][:T, c], roll["live"][:T, c], roll["last"][:T, c], roll["memory"][c],
                                           roll["clock"][:T, c], roll["act"][:T, c], roll["logp"][:T, c], adv[:, c], ret[:, c], on[:, c], value0[:, c], roll["again"][:T, c],
                                           roll["was"][:T, c], roll["hold"][:T, c], roll["heat"][:T, c], roll["pick"][:T, c], roll["sight"][:T, c] if a.deeds else None,
                                           roll["parts"][:T + 1, c] if a.lent else None)
                    (loss / (a.pieces // a.steps)).backward()
                    sums.append(stat)
                    yield
                flat = torch.cat([p.grad.flatten() for p in self.params])
                dist.all_reduce(flat)
                flat /= dist.get_world_size()
                size_ = flat[:self.hands].norm()
                for part in (flat[:self.hands], flat[self.hands:]):
                    part *= (a.leash / (part.norm() + 1e-6)).clamp(max=1)
                at = 0
                for p in self.params:
                    p.grad.copy_(flat[at:at + p.numel()].view_as(p))
                    at += p.numel()
                for opt in filter(None, (self.opt, self.tongue)):
                    opt.step()
                    opt.zero_grad(set_to_none=False)
        with torch.no_grad():
            torch._foreach_lerp_(self.slow, self.params, 1 / 64)
        self.warm.study()
        stat = torch.stack(sums).mean(0)
        dist.all_reduce(stat)
        kl, var, stick, buttons, far, drift, right = (stat / dist.get_world_size()).tolist()
        self.moved = 0.9 * self.moved + 0.1 * min(kl, 4 * a.kl)  # how far the hands went with one round, on average: that is held steady, whatever the game; one jolt does not count for more than four
        for group in self.opt.param_groups:
            group["lr"] = max(group["lr"] * (a.kl / max(self.moved, a.kl / 10)) ** 0.1, 1e-5)
            group["lr"] = min(group["lr"], a.rate * 2 * max(1 - self.over, 0.1))  # bold at first, careful towards the end
        self.stats = dict(says=right, kl=kl, explained=var, stick=stick, buttons=buttons, far=far, drift=drift, lr=group["lr"], scale=self.scale, grad=float(size_), adv=float(std))

    def run(self):
        a = self.a
        self.scale_t = torch.ones((), device=self.dev)
        while not (self.fleet.slot["ready"] == 1).all():
            time.sleep(0.1)
        for q in np.flatnonzero(self.rng.random(a.games) < 0.6 * (len(self.tasks) > 0)):
            self.rise(q)
        for g in range(a.groups):
            self.fleet.go(g, np.zeros((a.games // a.groups, len(self.pad.sizes)), int), who=False)
        study, start, last, before = None, time.time(), time.time(), self.played
        stop = torch.zeros(2, device=self.dev, dtype=torch.float64)
        while not stop[0]:
            k = self.rounds
            roll, old = self.rolls[k % 2], self.rolls[(k + 1) % 2]
            old_end = (old["pay"], old["end"])
            roll["rgb"][0] = old["rgb"][a.span]
            if a.lent:
                roll["parts"][0] = old["parts"][a.span]
            for t in range(a.span):
                for g in range(a.groups):
                    self.turn(g, t, roll, k)
                    if t == 0:
                        m = self.fleet.groups[g]
                        old_end[0][a.span, m], old_end[1][a.span, m] = roll["pay"][0, m], roll["end"][0, m]
                        if g == a.groups - 1 and k > self.first_round:
                            study = self.learn(old, roll["value"][0].clone())
                    elif study is not None:
                        for _ in range(a.bites):
                            next(study, None)
            for _ in study or ():
                pass
            study = None
            self.scale_t.fill_(self.scale)
            self.rounds += 1
            if self.rounds % 8 == 0:
                self.refresh()
            if time.time() - last > a.every or self.rounds % 64 == 0:
                if self.found:
                    self.spool()
            if self.rounds % 16 == 0:
                x = torch.tensor([self.played - before], device=self.dev, dtype=torch.float64)
                dist.all_reduce(x)
                rows = [None] * dist.get_world_size()
                dist.all_gather_object(rows, self.silent)
                silent, self.silent = sum(rows, []), []
                dist.all_gather_object(rows, self.ended)
                self.ended = []
                self.share(sum(rows, []))
                now = time.time()
                if self.rank == 0:
                    self.tell(x.item() / (now - last), sum(rows, []), now - start, self.waited / (now - last), silent)
                self.waited = 0.0
                before, last = self.played, now
                stop[1] = max((now - start) / (a.hours * 3600), self.played * dist.get_world_size() / (a.limit * 1e6))  # how much of this shift is over
                stop[0] = (self.home / "STOP").exists() or stop[1] > 1
                dist.broadcast(stop, 0)
                self.over = stop[1].item()
            if self.rounds % 64 == 0 and self.rank == 0:
                self.keep("last.pt")
        if self.rank == 0:
            self.keep("last.pt")
        self.fleet.close()

    def keep(self, name):
        torch.save(dict(net=self.net.state_dict(), slow={k: x for (k, _), x in zip(self.net.named_parameters(), self.slow)}, opt=self.opt.state_dict(), tongue=self.tongue.state_dict() if self.tongue else None, rounds=self.rounds, played=self.played, cards=len(self.a.cards), wide=self.a.wide, common=self.common.tolist(), spent=(self.spent * len(self.a.cards)).tolist(), mastered=sorted(self.mastered),
                        odds={int(y): x.tolist() for y, x in self.odds.items()}, need=self.need), self.home / "tmp.pt")
        os.replace(self.home / "tmp.pt", self.home / name)
        torch.save(self.warm.net.state_dict(), self.home / "warm.pt")

    def spool(self):
        """The newest looking of the last seconds, some that paid, some from the front, a few of any kind."""
        self.rng.shuffle(self.found)
        self.found.sort(key=lambda x: -x["new"] * (x["why"] == "new"))
        self.found = [x for why, many in (("new", 24), ("paid", 16), ("rare", 16), ("front", 700), ("cross", 64), ("any", 8)) for x in [y for y in self.found if y["why"] == why][:many]]
        folder = self.home / "spool"
        folder.mkdir(exist_ok=True)
        new = folder / f"new_{self.a.name}_{self.rank}"
        torch.save(self.found, new)
        os.replace(new, folder / f"{time.time_ns()}_{self.rank}.pt")
        self.found = []

    def tell(self, speed, lives, seconds, waited, silent):
        row = dict(seconds=round(seconds), rounds=self.rounds, played=self.played * dist.get_world_size(), speed=round(speed), waits=round(waited, 2), lives=len(lives),
                   **{k: float(f"{v:.3g}") for k, v in self.stats.items()})
        if lives:
            row["age"], row["stars"], row["over"] = round(float(np.mean([x[2] for x in lives])) / 10, 1), [], {}
            for star, keys in enumerate(self.way.keys):  # each star: how many whole tries came to which step, and (for the examiner) how many really took one
                rows = [x for x in lives if x[0] == star]
                at = np.array([x[1] for x in rows] or [0])
                if star >= self.way.stars and not keys:
                    continue
                row["stars"].append(dict(steps=[y % NAMES for y in keys], tries=len(rows), reach=[round(float((at >= r).mean()), 3) for r in range(1, at.max() + 1)], won=round(float(np.mean([x[3] for x in rows] or [0])), 3),
                                         truth=round(float(np.mean([x[5] > 0 for x in rows] or [0])), 3), level=round(float(np.mean([np.flatnonzero(x[4]).max(initial=0) for x in rows] or [0])), 2)))
                if star >= OVER:  # the same for those who came straight from the star before
                    row["over"][star - OVER] = row["stars"].pop() | dict(own=int(self.way.own[star]))
            hard = sorted(((self.need.get(y, 1.0), y) for keys in self.way.keys for y in keys), reverse=True)[:8]
            row["warm"] = {int(y): self.warm.exam(y % NAMES) for _, y in hard}
            row["first"] = {int(y): [round(float(p[0]), 2), int(n[0])] for y, (p, n) in self.first.items()}
        row["odds"] = {int(y): [[round(float(p), 2) for p in odds], [int(n) for n in tries]] for y, (odds, tries) in self.odds.items()}
        row["mastered"] = sorted(self.mastered)
        if self.a.deeds:  # the errands he gave himself most often, and at how many steps forward he was on them
            row["deeds"] = {int(y): [int(self.chose[y]), int(self.helped[y])] for y in np.argsort(-self.chose - 1000 * self.helped)[:12] if self.chose[y]}
            self.chose[:], self.helped[:] = 0, 0
        elif self.a.voice:  # the whole tries in which nobody told him where to go: how many for each star, and how many came to its end
            row["agree"], self.agree = round(float(self.agree[0] / max(self.agree[1], 1)), 3), np.zeros(2)
            row["silent"] = {star: [len(x), sum(x)] for star in sorted({s for s, _ in silent}) if (x := [w for s, w in silent if s == star])}
        if self.scouted:
            row["scouts"] = {int(y): x for y, x in self.scouted.items()}  # the step, how often a scout found it, in how many tries (of this card)
        if self.nerves is not None:
            row["felt"] = [round(1000 * float(x), 2) for x in self.felt]  # in a thousand moments: hurt, a step forward, something good, a foe struck, a life lost
        row["spent"] = [round(int(k) * dist.get_world_size() / 1e6, 2) for k in self.spent[:self.way.stars]]  # million decisions
        row["best"] = [[int(self.common[star]), rows[0]["far"] + 1, len(rows)] for star, rows in enumerate(self.tops) if rows]
        with open(self.home / "learn.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


def main(rank, a):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(a.port))
    torch.cuda.set_device(a.cards[rank])
    dist.init_process_group("nccl", rank=rank, world_size=len(a.cards))
    card = Card(rank, a)
    for p in card.params:
        dist.broadcast(p.data, 0)
    card.first_round = card.rounds
    dist.barrier()
    card.run()
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--game", default="sm64")
    for key, x in dict(games=1024, groups=2, span=32, wide=1, epochs=1, steps=4, pieces=16, bites=1, seed=1, patience=600, port=29511, cores=64).items():
        p.add_argument(f"--{key}", type=int, default=x)
    for key, x in dict(rate=1.5e-4, gamma=0.997, lam=0.95, clip=0.2, idle=0.04, leash=0.5, kl=0.01, hours=100.0, news=0.15, audit=0.02,
                       every=15.0, voice=0.0, silent=0.125, relive=0.12, copy=0.5, hold=1.0, warm=1.0, steady=0.7, limit=1e9).items():
        p.add_argument(f"--{key}", type=float, default=x)
    p.add_argument("--cards", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--collect", action="store_true")
    p.add_argument("--lent", action="store_true", help="the body has DINO's eyes beside its own")
    p.add_argument("--wishes", action="store_true", help="a grown body is told an errand (take: yellow star) where it otherwise hears the name of the next place")
    p.add_argument("--grown", default="", help="the body from our own games: zero, or the run it practised in")
    p.add_argument("--score", action="store_true", help="nobody tells him anything: no coach, no names, no way; he is paid as the game's own score rises. Only for our own games")
    p.add_argument("--deeds", action="store_true", help="with --score: he gives himself errands out of deeds.json and learns which one helps when")
    p.add_argument("--senses", default="", help="the run in our own games whose senses pay for pain and success")
    p.add_argument("--scouts", default="", help="the run in our own games whose body plays a few lives where the player never gets through")
    p.add_argument("--many", type=int, default=64, help="so many scouts among the games of each group")
    p.add_argument("--first", type=int, default=0, help="the first of its processors")
    a = p.parse_args()
    a.home = str(ROOT / "runs/lab/reflex" / a.name)
    a.name = a.name.replace("/", "_")
    Path(a.home).mkdir(parents=True, exist_ok=True)
    if a.score:
        assert a.game != "sm64", "a foreign game's own numbers never teach"
        deeds = json.loads((Path(a.home) / "deeds.json").read_text()) if a.deeds else []
        a.deeds, a.voice = len(deeds), 1.0 if deeds else a.voice
        (Path(a.home) / "names.json").write_text(json.dumps(["unclear"] + ["win the game"] * POINTS + deeds))
        (Path(a.home) / "wishes.json").write_text(json.dumps([""] * (POINTS + 1) + deeds))
        (Path(a.home) / "ladder.json").write_text(json.dumps(dict(stars=[dict(steps=list(range(1, POINTS + 1)), names=[f"{k} of {POINTS} points" for k in range(1, POINTS + 1)], whole=True, over=[], must=[])])))
    (Path(a.home) / "STOP").unlink(missing_ok=True)
    try:
        mp.spawn(main, (a,), len(a.cards))
    finally:
        Path(f"/dev/shm/reflex_{a.name}_store").unlink(missing_ok=True)
