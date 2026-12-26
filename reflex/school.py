"""The school: a body practises on our own games, thousands of lives at once, and learns above all to use its notebook.

Every pupil meets the same foe several times in a row. After a moment that went wrong or right a note goes into its notebook;
notes are what it keeps from one try to the next, the network itself learns only slowly and for all pupils together. In part
of the series somebody who knows the foe (here the game itself, later a language model that watched the replay) adds words."""
import argparse
import copy
import json
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from reflex import yards
from reflex.body import B, BOUNCED, HURT, L, LANDED, S, TOLD, Body, draw, pads, weigh
from reflex.words import Words
from reflex.yards import BUTTONS, SEALED, Yards

ROOT = Path(__file__).resolve().parents[1]
FIGHTS = ["duel", "trick"]  # games that tell the facts of a fight; the others tell what stands nearest
HELD = ["star_isles", "ashen_keep", "leaps", "vault_job", "strange_kitchen", "ring_of_beasts"]  # never practised here: for the examination
ROOM = "playroom"  # full of things out of the library: there only the word says what is wanted
PLAIN = 36  # from here on a game's own facts
MODE, BLOW, SINCE, HARM, REST = (PLAIN + k for k in range(5))
WORTH = PLAIN + 26  # whether the last hit on the foe counted in full
NOTES, PAGE, RING, RULES = 24, 8, 8, 3  # notes a pupil can keep; how many of them only somebody else writes; moments it can look back on; rules
SECRET = PLAIN + 27
CROWDS = (32, 64, 128)  # what the card does in a turn is recorded once for so many lives and then only played back
EMPTY, RULE, CLEAR = -1, -2, -3  # writes that are no notes of a moment
KEPT, APART_, AFTER = 2, 15, 20  # mistakes of a try that are practised again; steps between two copies of a running fight; how long after the blow it must live
SECRETS, ORDERS = ["", "back", "after", "heavy", "parry"], ["roll", "jump", "raise the shield", "wait", "strike", "strike twice", "strike three times"]
NEVER = [f"{x} only" for x in ("back jump", "left heavy", "right third", "after jump", "wind heavy", "after back", "wind left", "dizzy third")]  # pairs kept for the examination
SAID = json.loads(Path(__file__).with_name("said.json").read_text())  # many ways to say the same, written by a language model
SEEN = [3, 22, 23, 24, 25, 26, 27, 31] + [PLAIN + k for k in (7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, *range(32, 48))]  # what eyes would see
EYED = [k for k in SEEN if k >= PLAIN]
BROAD = [3, 9, *range(13, 34), 35]  # what a teacher sees in every game: the way to what is wanted, its own motion
NUMBERS = len(BROAD) + 15 + 8 + 1 + len(EYED) + 92 - PLAIN


def shares(k, of, first=0, last=64):
    """Of cores first..last for school k of several on this machine: a core for its driver, and for the games all but one thread of it."""
    cuts = np.linspace(first, last, of + 1).astype(int)
    mine = [c + t for c in range(cuts[k], cuts[k + 1]) for t in (0, 64)]
    return mine[:2], mine[1:]


def named(table, columns):
    """The columns of a table by their names; columns: how many numbers belong to each name"""
    return {k: x.squeeze(-1) if many == 1 else x for (k, many), x in zip(columns.items(), table.split(list(columns.values()), -1))}


def worth(truth, before, first, fight, a):
    """What a step was worth, and in a fight what was dealt. A fight: blows dealt and taken, the end. Elsewhere: metres on the way to what is wanted, a step done, a share of the game, a treat"""
    now, was = ([x[:, k] for k in (yards.LEFT, yards.WANT, PLAIN + 7)] for x in (truth, before))
    dealt, done = np.maximum(was[2] - now[2], 0) * ~first * fight, truth[:, yards.ENDED]
    same = (now[0] >= 0) & (was[0] >= 0) & (now[1] == was[1]) & ~first
    nearer = (np.where(same, np.clip(was[0] - now[0], -1.5, 1.5) * 0.1, 0) + (truth[:, yards.DONE] > 0) * 0.7 + np.clip(truth[:, yards.GAIN], -0.3, 0.3) * 10
              + np.minimum(truth[:, yards.TREAT], 3) * 0.1 - truth[:, yards.DIED])
    return (a.deal * dealt - a.pain * truth[:, yards.HURT] + a.win * (done == 2) - a.lose * (done == 1) - 0.002 + nearer * ~fight * ~first).astype(np.float32), dealt


class Room:
    """One card with its pupils."""

    def __init__(self, rank, a):
        self.rank, self.a, self.dev = rank, a, f"cuda:{a.cards[rank]}"
        torch.cuda.set_device(self.dev)
        torch.manual_seed(a.seed * 100 + rank)
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        self.home, self.rng = Path(a.home), np.random.default_rng(a.seed * 100 + rank)
        self.words = Words(self.dev)
        drive, play = shares(rank, len(a.cards), a.first, a.last)
        os.sched_setaffinity(0, drive)
        n = self.n = a.pupils
        s = torch.load(self.home / "last.pt", map_location=self.dev, weights_only=True) if (self.home / "last.pt").exists() else None
        self.games = [p.name for p in sorted((ROOT / "games/play").iterdir()) if (p / "game.gd").exists() and p.name not in SEALED + HELD + [ROOM]] if a.games == ["all"] else list(a.games)
        stock = (s["rounds"] if s else 0) * 100 + 50 * rank  # each playroom has loaded other things, and other ones every time the school opens
        self.games += [f"{ROOM}:stock={stock + k}" for k in range(a.rooms)]
        self.fights, self.rooms = np.array([g in FIGHTS for g in self.games]), np.array([g.startswith(ROOM) for g in self.games])
        kinds = [(self.fights, a.fights), (self.rooms, a.playing), (~self.fights & ~self.rooms, 1 - a.fights - a.playing)]
        self.odds = sum(some * share / max(some.sum(), 1) for some, share in kinds)
        self.odds /= self.odds.sum()
        self.yards = Yards(self.games, n, f"{a.name}_{rank}", groups=1, wide=len(play), boot=play, play=play, exe=ROOT / a.engine, logs=self.home / f"games{rank}", draws=bool(a.eyes), names=bool(a.eyes), moments=(2 + KEPT) * n if a.redo else 0)
        torch.cuda.cudart().cudaHostRegister(self.yards.map.ctypes.data, self.yards.map.nbytes, 0)
        self.fast, self.slow = torch.cuda.Stream(self.dev, priority=-1), torch.cuda.Stream(self.dev)  # playing goes before learning
        torch.cuda.set_stream(self.fast)
        self.rgb = torch.from_numpy(np.asarray(self.yards.rgb))
        self.rounds, self.played, self.scale, self.level = 0, 0, 1.0, a.level
        self.net = Body(0 if a.eyes else s["net"]["eyes.0.weight"].shape[1] if s else NUMBERS, 96, a.size, finds=bool(a.eyes)).to(self.dev)
        self.opt = torch.optim.Adam(self.net.parameters(), a.rate, eps=1e-5, fused=True)
        if s:
            self.net.load_state_dict(s["net"], strict=False)
            self.rounds, self.played, self.level = s["rounds"], s["played"], s["level"]
            kept, now = s["opt"], self.opt.state_dict()
            if len(kept["param_groups"][0]["params"]) <= len(now["param_groups"][0]["params"]):  # parts that are new stand at the end and know nothing yet
                kept["param_groups"][0]["params"] = now["param_groups"][0]["params"]
                self.opt.load_state_dict(kept)
        self.params, size, dev = list(self.net.parameters()), a.size, self.dev
        self.actor = copy.deepcopy(self.net).requires_grad_(False)  # the one that plays: the other one changes while it learns
        self.guide, both = None, size
        if a.teacher and a.follow > 0:  # one who learned the same school from numbers shows what it would do; it keeps a notebook of its own
            s = torch.load(ROOT / "runs/lab/reflex" / a.teacher / "last.pt", map_location=dev, weights_only=True)
            self.guide = Body(s["net"]["eyes.0.weight"].shape[1], 96, s["a"]["size"]).to(dev).eval().requires_grad_(False)
            self.guide.load_state_dict(s["net"], strict=False)
            both = size + self.guide.size
        # who sits where
        self.plays, self.before = np.zeros(n, np.int64), np.zeros((n, 96))  # which game; what was true a step ago
        self.foe, self.tries, self.told = np.zeros(n, np.int64), np.full(n, a.tries), np.zeros(n, bool)
        self.on, self.fresh, self.age = np.zeros(n, bool), np.ones(n, bool), np.zeros(n, np.int64)
        self.just = np.zeros((n, 4), bool)  # what had happened a step ago: see `notice` in body.py
        self.wishes, self.goal, self.tip, self.thing = np.zeros(n, np.uint32), np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)  # thing: what that is called which is wanted
        self.called, self.listed, self.obeyed = np.zeros((n, 2048), np.int64), np.zeros(n, np.uint32), []  # which words the names of a game's things are, by their numbers there
        # on the card there is one place more than there are pupils: rows of a turn that nobody needs go there
        self.memory, self.last = torch.zeros(n + 1, both, device=dev), torch.zeros(n + 1, 3, dtype=torch.long, device=dev)  # its own memory, then the teacher's
        self.back = torch.zeros(RING, n + 1, both, dtype=torch.half, device=dev)  # the last moments, to note one of them afterwards
        self.facts = np.zeros((RING, n, 5), np.float32)  # and what was true of them
        self.hard = np.zeros(n)  # how hard this foe is made for it
        self.lore = [""] * n  # the secret of its foe, for those who may tell it
        self.missed = [[] for _ in range(n)]  # what somebody who knows would tell after this try
        self.felt, self.hits = np.zeros((n, 4), np.float32), [[] for _ in range(n)]
        self.hurts, self.won, self.took = [[] for _ in range(n)], np.zeros(n, bool), np.zeros(n)
        # the notebooks: a moment, what kind of note, which words, what was true then (for the lesson of looking up only)
        self.notes = dict(key=torch.zeros(n, NOTES, both, dtype=torch.half, device=dev), kind=torch.zeros(n, NOTES, dtype=torch.long, device=dev),
                          word=torch.zeros(n, NOTES, dtype=torch.long, device=dev), there=torch.zeros(n, NOTES, device=dev), fact=torch.full((n, NOTES, 5), -9.0, device=dev),
                          rule=torch.zeros(n, RULES, dtype=torch.long, device=dev))
        self.at = np.zeros((n, 3), np.int64)  # the next free line among its own notes, among those it was given, among the rules
        self.writes = []
        # each plays on by itself: how many steps it has made (a round has `span`), its own clock, the last round it has begun; and who waits for something else than its game
        self.step, self.clock, self.begun, self.aside = np.zeros(n, np.int64), np.zeros(n, np.int64), np.full(n, -1), np.zeros(0, np.int64)
        self.closed_rounds, self.open_rounds = 0, 2  # rounds that nobody writes any more, and rounds that may be written
        # moments of its fights that sleep: two that are renewed all the time, and those from which something went wrong soon after
        self.asleep = dict(memory=torch.zeros(2 + KEPT, n, both, device=dev), last=torch.zeros(2 + KEPT, n, 3, dtype=torch.long, device=dev), age=np.full((2 + KEPT, n), -1))
        self.waits = []
        self.redo, self.again, self.until, self.redone = [[] for _ in range(n)], np.full(n, -1), np.zeros(n, np.int64), np.full(n, -1)
        self.passed = []
        self.old = deque(maxlen=max(a.shelf, 1))  # rounds of play that are studied again: what the teacher would have done there stays true
        self.ended, self.stats = [], {}
        while (self.yards.sleeper["state"][:len(self.games)] != 1).any():
            time.sleep(0.05)
        ids = [self.words.ids([self.yards.card(k)["buttons"].get(b, "") for b in BUTTONS]) for k in range(len(self.games))]
        self.mean = torch.stack([self.words.mean[i] for i in ids])
        self.phrases = {k: self.words.ids(v) for k, v in SAID.items()}
        self.meaning, self.known = torch.zeros(0, self.words.mean.shape[1], device=dev), 0  # what the first `known` words mean, in a place that never moves
        self.unheard, self.asked, self.pool = set(), None, ThreadPoolExecutor(1)
        self.look_up()

    # ---------------------------------------------------------------- playing
    def _choose(self, see, before, goal, thing, last, memory, truth, notes, plays):
        with torch.autocast("cuda", torch.bfloat16):
            seen = self.actor.see(see, before, self.meaning[thing])[0] if self.a.eyes else self.actor.eyes(see)
            memory = self.actor.remember(seen, self.meaning[goal], last, memory)
            h = self.actor.settle(memory)
            read, _ = self.actor.look_up(h, notes["keys"], notes["kind"], self.meaning[notes["word"]], notes["there"], self.meaning[notes["rule"]], (notes["rule"] > 0).float())
            stick, look, press = self.actor.hands(h, read, last, self.mean, plays)
            value = self.actor.judge(torch.cat([h, read, truth], -1)).squeeze(-1)
            felt = self.actor.feel(h)
        act = draw(stick, look, press)
        return act, weigh(stick, look, press, act, last)[0], value.float() * self.scale_t, memory.float(), felt.float()

    def _show(self, see, goal, last, memory, notes, plays):
        """What the teacher would do in the pupil's place"""
        w, with_ = self.meaning, self.guide
        with torch.autocast("cuda", torch.bfloat16):
            memory = with_.remember(with_.eyes(see), w[goal], last, memory)
            h = with_.settle(memory)
            read, _ = with_.look_up(h, notes["guide_keys"], notes["kind"], w[notes["word"]], notes["there"], w[notes["rule"]], (notes["rule"] > 0).float())
            hands = with_.hands(h, read, last, self.mean, plays)
        return memory.float(), torch.cat(hands, -1).half()

    @staticmethod
    def tame(truth):
        """The critic's numbers, none of them huge"""
        x = truth.clone()
        x[..., 0], x[..., 10], x[..., 92:] = x[..., 0] / 600, 0, 0
        return x.clamp(-30, 30) / (1 + x.abs().clamp(max=30) / 3)

    def numbers(self, truth, tamed, fight, wide):
        """What somebody without eyes is told, for a net with `wide` inputs"""
        if wide == len(SEEN):  # one that has met fights only
            return tamed[:, self.columns[0]]
        one = lambda k, many: torch.nn.functional.one_hot(truth[:, k].long().clamp(-1, many - 1) + 1, many + 1).float()
        fight = fight.float()[:, None]
        return torch.cat([tamed[:, self.columns[1]], one(12, 14), one(34, 7), fight, tamed[:, self.columns[2]] * fight, tamed[:, PLAIN:92] * (1 - fight)], -1)

    def begin(self, i):
        """Pupil i starts its next try, against the next foe when it has had all its tries."""
        r = self.rng
        if self.again[i] >= 0:  # that was a mistake lived again
            self.missed[i], self.hurts[i], self.hits[i] = [], [], []
        self.again[i] = -1
        if self.redo[i] and self.redone[i] >= max(self.step[i] // self.a.span, self.closed_rounds):  # one a round: it waits for the next
            self.on[i], self.yards.slot["ready"][i] = False, 0
            self.waits.append(i)
            return
        if self.redo[i]:
            k, until, left = self.redo[i].pop()
            if left > 1:
                self.redo[i].append((k, until, left - 1))
            self.again[i], self.until[i] = k, until
            self.on[i], self.fresh[i], self.age[i], self.felt[i] = False, True, self.asleep["age"][k, i], 0
            self.yards.start(i, len(self.games) + self.place[k, i] * self.n + i, hard=self.hard[i])
            return
        self.redo[i] = []
        self.asleep["age"][:, i] = -1
        self.tries[i] += 1
        if self.tries[i] >= (self.a.tries if self.fights[self.plays[i]] else 2):
            self.plays[i] = r.choice(len(self.games), p=self.odds)
            self.tries[i], self.told[i] = 0, r.random() < self.a.told and self.fights[self.plays[i]]
            self.hard[i] = self.a.hard if self.a.hard >= 0 else self.level * (1 if r.random() < 0.6 else r.random())
            self.foe[i] = self.a.only if self.a.only >= 0 else r.integers(self.a.foes) if self.a.foes else r.integers(1 << 20)
            self.at[i] = 0
            self.writes = [w for w in self.writes if w[0] != i]
            self.writes.append((i, EMPTY))
        self.missed[i], self.hurts[i], self.hits[i], self.felt[i] = [], [], [], 0
        self.on[i], self.fresh[i], self.age[i] = False, True, 0
        if self.fights[self.plays[i]]:
            self.yards.start(i, int(self.plays[i]), seed=int(self.foe[i]) * 64 + int(self.tries[i]) + 8 * int(r.integers(7)), hard=self.hard[i])
        else:  # the same place again on the second try
            self.yards.start(i, int(self.plays[i]), seed=int(self.foe[i]), hard=float(self.foe[i] % 997) / 997)

    def over(self, i, done, took):
        self.won[i], self.took[i] = done == 2, took

    def tell(self, i):
        """After a try, somebody who knows the foe says what should have been done where it went wrong, and what kind of foe it is:
        in ever other words, not all of it, and not always right."""
        r, some, say = self.rng, self.missed[i], self.phrases
        for _, word, key, fact in [some[j] for j in r.permutation(len(some))[:3]]:
            order = self.words.text[word] if r.random() > 0.08 else str(r.choice(ORDERS))
            self.writes.append((i, TOLD, int(r.choice(say[order])), key, fact))
        if r.random() < 0.6:
            self.explain(i)

    def explain(self, i):
        """The rules on the first page: what kind of foe it is, besides what is true of every foe"""
        r, say = self.rng, self.phrases
        if self.games[self.plays[i]] == "trick":
            secret = f"{self.lore[i]} only" if self.lore[i] else ""
        else:
            secret = SECRETS[int(self.yards.truth[i, SECRET])]
        if r.random() < 0.06:
            secret = str(r.choice(self.some))
        self.writes.append((i, CLEAR))
        parts = secret.split()
        if len(parts) == 3 and r.random() < 0.5:  # two conditions, each in a rule of its own
            self.writes += [(i, RULE, int(r.choice(say[f"{x} only"]))) for x in r.permutation(parts[:2])]
        elif secret:
            self.writes.append((i, RULE, int(r.choice(say[secret]))))
        for _ in range(r.integers(2 if secret else 3)):
            self.writes.append((i, RULE, int(r.choice(say["plain"]))))

    def write(self, who):
        """What was noted by these goes into their notebooks"""
        z, rows, who = self.notes, {}, set(who.tolist())
        writes, self.writes = [w for w in self.writes if w[0] in who], [w for w in self.writes if w[0] not in who]
        for w in writes:
            i, kind = w[0], w[1]
            if kind == EMPTY:  # a new foe: an empty notebook
                rows = {k: v for k, v in rows.items() if k[0] != i}
                z["there"][i], z["rule"][i] = 0, 0
                continue
            if kind == CLEAR:
                z["rule"][i], self.at[i, 2] = 0, 0
                continue
            if kind == RULE:
                z["rule"][i, self.at[i, 2] % RULES] = w[2]
                self.at[i, 2] += 1
                continue
            told = kind == TOLD
            at = NOTES - PAGE + self.at[i, 1] % PAGE if told else self.at[i, 0] % (NOTES - PAGE)
            self.at[i, int(told)] += 1
            rows[i, at] = w
        if rows:
            i, at = (torch.tensor(x, device=self.dev) for x in zip(*rows))
            z["key"][i, at] = torch.stack([w[3] for w in rows.values()])
            z["kind"][i, at], z["word"][i, at] = (torch.tensor([w[k] for w in rows.values()], device=self.dev) for k in (1, 2))
            z["fact"][i, at], z["there"][i, at] = torch.from_numpy(np.stack([w[4] for w in rows.values()])).to(self.dev), 1.0

    def look_up(self):
        """Words that nobody has met are worked out beside the play; then the card is told what they mean"""
        if self.asked and not self.asked.done():
            return
        if self.asked:
            self.asked.result()
        many, self.asked = len(self.words.mean), None
        if many > len(self.meaning):
            self.meaning = torch.zeros(max(2 * many, 8192), self.words.mean.shape[1], device=self.dev)
            self.known, self.turns = 0, {}  # what is recorded reads the old place
        if many > self.known:
            self.meaning[self.known:many] = self.words.mean[self.known:many]
            self.known = many
        if self.unheard:
            self.asked, self.unheard = self.pool.submit(self.words.ids, sorted(self.unheard)), set()

    def quiet(self):
        """Nobody else may use the card while its work is written down"""
        if self.asked:
            self.asked.result()

    def hear(self, i):
        """What is wanted in the games i now. Returns whether the words are known; who hears new ones waits until somebody has looked them up."""
        y, known = self.yards, np.ones(len(i), bool)
        for j in np.flatnonzero(y.page["wishes"][i] != self.wishes[i]):
            q, wish = i[j], y.wish(i[j])
            fight = self.fights[self.plays[q]]
            said = [f"{wish[0]} the foe" if fight else f"{wish[0]}: {wish[1]}"[:80], wish[3] if fight else "", "" if fight else wish[5]]
            if self.unknown(said):
                known[j] = False
                continue
            self.wishes[q] = y.page["wishes"][q]
            self.goal[q], self.tip[q], self.thing[q] = self.words.ids(said)
            if self.games[self.plays[q]] == "trick" and wish[4] != self.lore[q]:
                self.lore[q] = wish[4]
                if self.told[q] and self.rng.random() < 0.4:  # somebody knew it beforehand
                    self.explain(q)
        for q in i[y.names["changes"][i] != self.listed[i]] if self.a.eyes else []:  # names that nobody has worked out yet count as none until then
            names = y.called(q)
            if not self.unknown(names):
                self.listed[q] = y.names["changes"][q]
            ids = [self.words.at.get(t, self.known) for t in names][:self.called.shape[1] - 1]
            self.called[q, 1:1 + len(ids)] = [k * (k < self.known) for k in ids]
        return known

    def unknown(self, texts):
        """Whether some of these words have never been met; they are looked up"""
        new = {t for t in texts if self.words.at.get(t, self.known) >= self.known}
        self.unheard |= new
        return bool(new)

    def front(self):
        """The step at which most are"""
        there = self.on & ~self.fresh
        return max(self.closed_rounds * self.a.span, int(np.median(self.step[there])) if there.any() else 0)

    def enter(self, who):
        """These begin a round: with the memory they have, and with what they have noted until now"""
        self.write(who)
        p, r, w = self.paper, torch.from_numpy(self.step[who] // self.a.span % 2).to(self.dev), torch.from_numpy(who).to(self.dev)
        p["memory"][r, w] = self.memory[w, :self.a.size]
        p["see"][r, 0, w] = p["see"][1 - r, self.a.span, w]
        for k, x in self.notes.items():
            p["notes"][k][r, w] = x[w]
        own, others = self.notes["key"][w].float().split([self.a.size, self.notes["key"].shape[-1] - self.a.size], -1)
        p["notes"]["keys"][r, w] = self.actor.keys(own)
        if self.guide:
            p["notes"]["guide_keys"][r, w] = self.guide.keys(others)
        self.begun[who] = self.step[who] // self.a.span

    @torch.no_grad()
    def turn(self, i):
        """The games i have played and drawn. What came of it goes onto paper, and whoever lives on gets the next pad."""
        a, y, new = self.a, self.yards, i[self.fresh[i]]
        if len(new):  # a new life goes on where the others are; what lies between stays empty
            self.step[new] = np.maximum(self.step[new], self.front())
            self.clock[new] += RING
            self.tip_was[new] = 0
        can = self.hear(i) & (self.step[i] < self.open_rounds * a.span)
        self.aside, i = np.concatenate([self.aside, i[~can]]), i[can]
        if not len(i):
            return
        begins = i[self.step[i] // a.span > self.begun[i]]
        if len(begins):
            self.enter(begins)
        truth, plays, goal, step, clock = y.truth[i], self.plays[i], self.goal[i], self.step[i], self.clock[i]
        first, again, fight, hurt, done = self.fresh[i], self.again[i] >= 0, self.fights[plays], truth[:, yards.HURT], truth[:, yards.ENDED]
        pay, dealt = worth(truth, self.before[i], first, fight, a)
        self.before[i] = truth
        well = (truth[:, yards.DONE] > 0) | (truth[:, yards.GAIN] > 0) | (truth[:, yards.TREAT] > 0)
        self.age[i] += ~(first & again)
        age = self.age[i]
        through = again & (done != 1) & (hurt <= 0) & ((age >= self.until[i]) | (done == 2))  # this time it went well
        cut = again & (done == 0) & (through | (hurt > 0))  # it ends here, but the fight would have gone on
        gone = (done > 0) | cut | (age >= np.where(fight, a.longest, a.long))
        fact, landed = truth[:, [MODE, BLOW, SINCE, HARM, REST]], self.landed(dealt, truth, fight, well & ~first)
        news = np.column_stack([truth[:, yards.GAIN] > 0, truth[:, yards.TREAT] > 0, (truth[:, yards.STRUCK] > 0) | (dealt > 0), (truth[:, yards.DIED] > 0) | (done == 1)]) & ~first[:, None]
        lately, self.just[i] = news | self.just[i] & ~first[:, None], news  # one has two pictures to notice it
        self.facts[clock % RING, i] = fact
        # what goes into the notebooks: what hurt, what worked, and what somebody who knows would have said
        if a.sense:  # in an examination only what it noticed itself, a tenth of a second later
            pain, hit, ago = self.felt[i, 0] > 0, self.felt[i, 1:].argmax(-1), (clock - a.ago - 1) % RING
        else:
            pain, hit, ago = hurt > 0, landed, (clock - a.ago) % RING
        pain, hit = pain & ~again, np.where(again, 0, hit)
        for j in np.flatnonzero(pain & (age > RING)):
            self.writes.append((i[j], HURT, 0, self.back[ago[j], i[j]].clone(), self.facts[ago[j], i[j]].copy()))
        for j in np.flatnonzero((hit > 0) & (age > RING) & (self.rng.random(len(i)) < 0.3)):
            self.writes.append((i[j], (LANDED, BOUNCED)[int(hit[j]) - 1], 0, self.back[ago[j], i[j]].clone(), self.facts[ago[j], i[j]].copy()))
        tip, due = self.tip[i], self.due[i]
        for j in np.flatnonzero((tip != self.tip_was[i]) & (tip > 0) & self.told[i]):  # the moment something should be done
            due[j] = [clock[j], tip[j]]
            self.key_due[i[j]] = self.back[(clock[j] - 1) % RING, i[j]]
            self.fact_due[i[j]] = fact[j]
        self.tip_was[i] = tip
        for j in np.flatnonzero((due[:, 1] > 0) & ((hurt > 0) | (clock - due[:, 0] > 6))):  # and it was not done
            what = self.words.text[due[j, 1]]
            if self.told[i[j]] and (hurt[j] > 0 if what in ("roll", "jump", "raise the shield") else self.dealt[i[j]] == 0):
                self.missed[i[j]].append((0, int(due[j, 1]), self.key_due[i[j]].clone(), self.fact_due[i[j]].copy()))
            due[j] = 0
        self.due[i], self.dealt[i] = due, np.where(due[:, 1] > 0, self.dealt[i] + dealt, 0)

        took = np.where(fight, 1 - truth[:, PLAIN + 7], truth[:, yards.PROGRESS])
        live, woke = ~gone, ~gone & first & again
        if a.redo:
            self.mind_sleepers(i, hurt, fight & ~again, live, woke, through)
        self.over(i[gone & ~again], done[gone & ~again], took[gone & ~again])
        for j in np.flatnonzero(pain | gone & (done == 1)):
            self.hurts[i[j]].append(int(age[j]))
        for j in np.flatnonzero(hit > 0):
            self.hits[i[j]].append((int(age[j]), int(hit[j])))
        for j in np.flatnonzero(gone):
            if a.eyes:
                self.obeyed.append((self.rooms[plays[j]], *y.names["score"][i[j]]))
            if not again[j]:
                self.ended.append((int(self.tries[i[j]]), bool(self.told[i[j]]), int(done[j]), float(took[j]), int(age[j]), int(plays[j]), float(truth[j, 93])))
                if self.told[i[j]]:
                    self.tell(i[j])
            self.begin(i[j])
        many = next(c for c in CROWDS if c >= len(i))
        rows, record, out = self.turns.get(many) or self.record(many)
        x = self.rows[:many]
        x[len(i):] = 0
        x[len(i):, 0] = self.n
        x[:len(i)] = np.column_stack([i, step // a.span % 2, step % a.span, goal, plays, clock % RING, first & live, live, woke, pay, cut, fact, hurt > 0, landed, lately, truth, self.thing[i]])
        rows.copy_(self.rows_[:many], non_blocking=True)
        if a.eyes:
            shown = y.names["seen"][i]
            self.shown[:len(i), :, 0], self.shown[:len(i), :, 1:] = self.called[i[:, None], shown["name"]], shown["cells"].view(np.int32)
            self.sights[:len(i)].copy_(self.shown_[:len(i)], non_blocking=True)
            torch._foreach_copy_(self.screens[:len(i)], [self.pictures[q] for q in i], non_blocking=True)
        record.replay()
        self.said_[:many].copy_(out, non_blocking=True)
        there = self.fast.record_event()
        y.send(self.step)  # while the card is busy
        there.synchronize()
        go, said = i[live], self.said[:len(i)][live]
        stick, look, bits = pads(said[:, :3].astype(np.int64))
        self.felt[go], self.fresh[go] = said[:, 3:], False
        s = y.slot
        s["stick"][go], s["look"][go], s["buttons"][go], s["late"][go], s["blind"][go] = stick, look, bits, self.late[go], not a.eyes
        y.next[go] = True
        self.step[i] += 1
        self.clock[i] += 1
        self.played_here += len(go)

    def mind_sleepers(self, i, hurt, fight, live, woke, through):
        """Moments of fights that sleep: copies of the running ones, now one, now the other; those before a blow are kept; a woken one goes on with the memory it had"""
        z, ages, T = self.asleep, self.asleep["age"], lambda x: torch.from_numpy(x).to(self.dev)
        for who in i[(hurt > 0) & fight]:  # the newest copy that is at least a second older than the blow
            old = [k for k in (0, 1) if 0 <= ages[k, who] <= self.age[who] - 10]
            if old:
                k, slot = max(old, key=lambda k: ages[k, who]), 2 + len(self.redo[who]) % KEPT
                self.redo[who] = [x for x in self.redo[who] if x[0] != slot] + [(slot, int(self.age[who]) + AFTER, 3)]
                self.swap(who, k, slot)
        for j in np.flatnonzero(~live & (self.again[i] >= 0)):
            self.passed.append(bool(through[j]))
            if through[j]:  # mastered for now
                self.redo[i[j]] = [x for x in self.redo[i[j]] if x[0] != self.again[i[j]]]
        if woke.any():
            who = i[woke]
            r, w, k = T(self.step[who] // self.a.span % 2), T(who), T(self.again[who])
            self.memory[w], self.last[w] = z["memory"][k, w], z["last"][k, w]
            self.paper["was"][r, w] = self.memory[w, :self.a.size]
            self.redone[who] = self.step[who] // self.a.span
        who = i[live & fight & (self.age[i] % APART_ == 0)]
        if len(who):
            k = self.age[who] // APART_ % 2
            for q, slot in zip(who, k):
                self.yards.keep(q, len(self.games) + self.place[slot, q] * self.n + q)
            ages[k, who] = self.age[who]
            z["memory"][T(k), T(who)], z["last"][T(k), T(who)] = self.memory[T(who)], self.last[T(who)]

    @torch.no_grad()
    def act(self, rows):
        """What the card does in a turn. A row for each life: who, round, step, goal, game, place in the ring, whether it begins, lives, was woken, pay, cut short, facts, events, the truth"""
        a, p, T = self.a, self.paper, self.a.span
        i, r, t, goal, plays, q = rows[:, :6].long().unbind(1)
        starts, live, woke, pay, cut = rows[:, 6:11].unbind(1)
        fact, event, truth, thing = rows[:, 11:].split([5, 6, 96, 1], -1)
        thing = thing[:, 0].long()
        begins, tamed, keep = starts > 0, self.tame(truth), 1 - starts * (1 - woke)
        number = lambda net, truth, tamed: self.numbers(truth, tamed, self.is_fight[plays], net.eyes[0].in_features)
        see = self.screen[:len(i)] if a.eyes else number(self.actor, truth, tamed)
        before = torch.where(begins[:, None, None, None], see, p["see"][r, t, i]) if a.eyes else see
        p["see"][r, t + 1, i] = see
        if a.eyes:
            p["sight"][r, t, i] = self.sights[:len(i)]
        last, memory, notes = self.last[i] * keep[:, None].long(), self.memory[i] * keep[:, None], {k: x[r, i] for k, x in p["notes"].items() if k != "fact"}
        act, logp, value, after, felt = self._choose(see, before, goal, thing, last, memory[:, :a.size], tamed, notes, plays)
        table = [torch.stack([logp, value, pay + a.gamma * value * cut, 1 - live, live, starts, woke], 1), fact, event, tamed]
        if self.guide:
            led = self.led_round(truth, plays, thing, i) if a.rooms else truth
            mind, shown = self._show(number(self.guide, led, self.tame(led)), goal, last, memory[:, a.size:], notes, plays)
            after = torch.cat([after, mind], -1)
            table.append(shown.float())
        self.memory[i], self.last[i], self.back[q, i] = after, act, after.half()
        p["floats"][r, t, i], p["longs"][r, t, i] = torch.cat(table, -1), torch.cat([act, last, goal[:, None], plays[:, None], thing[:, None]], -1)
        return torch.cat([act.float(), felt], -1)

    def led_round(self, truth, plays, thing, i):
        """The teacher knows where everything is, and nobody can copy that. So in a playroom he is told that what is wanted lies behind him on the right, until it has
        come into the picture (or when it left it three seconds ago): he turns round, as somebody does who looks for it"""
        x, y, ahead = truth[:, 19:22].unbind(1)
        wide = ahead * torch.tan(torch.deg2rad(truth[:, 35]) / 2)
        seen = (ahead > 0.1) & (y.abs() < wide) & (x.abs() < wide * 4 / 3)
        was, ago = self.sought[i].unbind(1)
        ago = torch.where(seen, 0, torch.where(thing == was, ago + 1, 99))
        self.sought[i] = torch.stack([thing, ago], 1)
        behind = truth.clone()
        behind[:, yards.LEFT] = 6
        behind[:, 13:22] = self.back_there
        return torch.where((self.is_room[plays] & (ago > 30))[:, None], behind, truth)

    @torch.no_grad()
    def record(self, many):
        """The card's work in a turn of so many lives: done once, written down, and from then on only played back, which costs the processor next to nothing"""
        rows = torch.zeros(many, self.rows.shape[1], device=self.dev)
        rows[:, 0] = self.n
        self.quiet()
        for _ in range(2):
            self.act(rows)
        torch.cuda.synchronize()
        record = torch.cuda.CUDAGraph()
        with torch.cuda.graph(record, stream=self.fast):
            out = self.act(rows)
        self.turns[many] = rows, record, out
        return self.turns[many]

    @staticmethod
    def landed(dealt, truth, fight, well):
        """In a fight: its blow counted (1) or bounced off (2); elsewhere: something went well (1)"""
        return np.where(fight, np.where(dealt > 0, np.where(truth[:, WORTH] < 0.5, 2, 1), 0), well)

    # ---------------------------------------------------------------- learning
    def swap(self, q, k, slot):
        """The copy in ring place k of pupil q is kept in `slot`; the ring gets the other's old place"""
        z = self.asleep
        self.place[k, q], self.place[slot, q] = self.place[slot, q], self.place[k, q]
        for x in (z["memory"], z["last"], z["age"]):
            x[slot, q] = x[k, q].clone() if isinstance(x, torch.Tensor) else x[k, q]
        z["age"][k, q] = -1

    def _loss(self, see, memory, was, floats, longs, aims, notes, dials, sight=None):
        """dials: 1, or 0 for a round of long ago, from which only the teacher and the facts can still be learned; how much its own experience counts, the teacher, and hands without a reason"""
        x, (new, own, lead, idle) = named(floats, self.floats) | named(longs, self.longs), dials.unbind()
        first, goal, last, truth, act, logp0, on, fact, event, plays, woke = (x[k] for k in ("first", "goal", "last", "truth", "act", "logp", "on", "fact", "event", "plays", "woke"))
        (adv, ret, value0), shown = aims.unbind(-1), x.get("shown")
        T, n = first.shape
        fight = self.is_fight[plays].float()
        with torch.autocast("cuda", torch.bfloat16):
            if self.a.eyes:
                now = see[1:]
                before = torch.where(first[..., None, None, None] > 0, now, see[:-1])
                seen, keys = self.net.see(now.flatten(0, 1), before.flatten(0, 1), self.meaning[x["thing"].flatten()])
                seen, (find, finds) = seen.view(T, n, -1), self.look_for(keys, sight.flatten(0, 1))
            else:
                seen = self.net.eyes(see[1:])
            mems, goal = [], self.meaning[goal]
            for t in range(T):
                memory = self.net.remember(seen[t], goal[t], last[t], memory * (1 - first[t, :, None]) + was * woke[t, :, None])
                mems.append(memory)
            h = self.net.settle(torch.stack(mems))
            keys = self.net.keys(notes["key"][..., :self.a.size].float())
            read, alike = self.net.look_up(h, keys, notes["kind"], self.meaning[notes["word"]], notes["there"], self.meaning[notes["rule"]], (notes["rule"] > 0).float())
            stick, look, press = self.net.hands(h, read, last, self.mean, plays)
            value = self.net.judge(torch.cat([h, read, truth], -1)).squeeze(-1).float()
            told, felt, where = self.net.tell(h).float(), self.net.feel(h).float(), self.net.sight(h).float()
            noticed = self.net.notice(h).float() if self.a.eyes else None
        logp, far, spread = weigh(stick, look, press, act, last)
        total = on.sum().clamp(min=1)
        ratio = (logp - logp0).exp()
        gain = torch.minimum(ratio * adv, ratio.clamp(1 - self.a.clip, 1 + self.a.clip) * adv)
        miss = torch.maximum((value - ret) ** 2, (value0 + (value - value0).clamp(-0.5, 0.5) - ret) ** 2)
        # the lesson of looking up: moments of the same blow, equally far from its fall, are alike; all others are not
        f, k = fact[:, :, None], notes["fact"][None]
        same = (f[..., 0] == k[..., 0]) & (f[..., 1] == k[..., 1]) & torch.where(f[..., 3] >= 0, (f[..., 3] - k[..., 3]).abs() < 0.12, (f[..., 2] - k[..., 2]).abs() < 0.12)
        there = notes["there"][None] * (on * fight)[..., None]
        score = self.net.sharp * 4 * (alike.float() - self.net.bar)
        match = torch.nn.functional.binary_cross_entropy_with_logits(score, same.float(), weight=there * (1 + 9 * same), reduction="sum") / (there * (1 + 9 * same)).sum().clamp(min=1)
        known = (torch.nn.functional.cross_entropy(told[..., :8].flatten(0, 1), fact[..., 0].long().clamp(0, 7).flatten(), reduction="none").view(T, n)
                 + (told[..., 8] - fact[..., 2].clamp(0, 3)) ** 2) * fight
        # where the things are that it can see, and its own motion (for one with eyes): numbers 13 to 31 and what follows from 36 on
        near = truth[..., PLAIN:92]
        seen_ = torch.cat([(near[..., 6:28:7] > 1.0).repeat_interleave(7, -1), (near[..., 34:56:7] > 1.0).repeat_interleave(7, -1)], -1) * (1 - fight[..., None])
        look_ = torch.cat([torch.nn.functional.smooth_l1_loss(where[..., :56], near, reduction="none") * seen_, torch.nn.functional.smooth_l1_loss(where[..., 56:63], truth[..., 22:29], reduction="none"),
                           torch.nn.functional.smooth_l1_loss(where[..., 63:66], truth[..., 19:22], reduction="none") * (truth[..., 11:12] > 0.5)], -1).sum(-1) if self.a.eyes else 0.0
        sense = (torch.nn.functional.binary_cross_entropy_with_logits(felt[..., 0], event[..., 0], reduction="none")
                 + torch.nn.functional.cross_entropy(felt[..., 1:].flatten(0, 1), event[..., 1].long().flatten(), reduction="none").view(T, n))
        a, follow = self.a, torch.zeros_like(sense)
        if shown is not None:  # do as the teacher would
            gs, gl, gp = shown.split([S, L, B], -1)
            gs, gl, q = gs.log_softmax(-1), gl.log_softmax(-1), gp.sigmoid()
            follow = ((gs.exp() * (gs - stick.log_softmax(-1))).sum(-1) + (gl.exp() * (gl - look.log_softmax(-1))).sum(-1)
                      + (torch.nn.functional.binary_cross_entropy_with_logits(press, q, reduction="none") - torch.nn.functional.binary_cross_entropy_with_logits(gp, q, reduction="none")).sum(-1))
        loss = ((new * (own * -gain + 0.25 * miss + idle * far) + lead * follow + a.tell * known + 0.3 * sense + 0.1 * look_) * on).sum() / total + a.match * match
        if a.eyes:
            loss = loss + a.find * find + 0.3 * (torch.nn.functional.binary_cross_entropy_with_logits(noticed, event[..., 2:], reduction="none").sum(-1) * on).sum() / total
        with torch.no_grad():
            kl = (((ratio - 1) - (logp - logp0)) * on).sum() / total
            var = 1 - ((ret - value) ** 2 * on).sum() / (((ret - (ret * on).sum() / total) ** 2) * on).sum().clamp(min=1e-6)
            hit = ((score > 0) & same) * there
            stat = torch.stack([kl, var, (spread * on).sum() / total, (far * on).sum() / total, match, hit.sum() / (same * there).sum().clamp(min=1),
                                hit.sum() / ((score > 0) * there).sum().clamp(min=1), (known * on).sum() / total,
                                ((felt[..., 0] > 0) * event[..., 0] * on).sum() / (event[..., 0] * on).sum().clamp(min=1),
                                ((felt[..., 1:].argmax(-1) == event[..., 1]) * (event[..., 1] > 0) * on).sum() / ((event[..., 1] > 0) * on).sum().clamp(min=1),
                                (follow * on).sum() / total, *(finds if a.eyes else [])])
        return loss, stat

    def look_for(self, keys, sight):
        """The lesson of words and things: where in the picture is what these names mean? sight [n, k, 1 + cells]: which words, and the places that show such
        a thing, a bit each. -> the loss, and how it did: how often the best place shows the thing; how often it would show it for another one's name;
        how sure it is that a thing is there when it is, and when it is not"""
        score, cells = self.net.find.score(keys, self.meaning[sight[..., 0].long()]), sight[..., 1:]
        shows = (cells[..., self.net.find.place // 32] >> self.net.find.place % 32 & 1).float()
        asked, many, chance = (sight[..., 0] > 0).float(), shows.sum(-1), score.log_softmax(-1)
        there, gone = asked * (many > 0), asked * (many == 0)
        many = many.clamp(min=1)
        loss = (there * (-(shows * chance[..., :-1]).sum(-1) / many - many.log()) - gone * chance[..., -1]).sum() / asked.sum().clamp(min=1)
        with torch.no_grad():
            best, nowhere = score[..., :-1].argmax(-1), chance[..., -1].exp()
            mean, on = lambda x, w: (x * w).sum() / w.sum().clamp(min=1), lambda place: shows.gather(-1, place[..., None])[..., 0]
            return loss, [mean(on(best), there), mean(on(best.roll(1, 1)), there * there.roll(1, 1)), mean(1 - nowhere, there), mean(1 - nowhere, gone)]

    def study(self):
        """A piece of what lies on the desk, there and back"""
        loss, stat = self._loss(**self.desk)
        (loss / (self.a.pieces // self.a.steps)).backward()
        return stat

    def start_study(self):
        """The desk, and what the card does with a piece that lies there: recorded as the turns are"""
        size, T = self.n // self.a.pieces, self.a.span
        lay = lambda x, *shape: torch.zeros(*shape, *x.shape[2:], dtype=x.dtype, device=self.dev)
        p = self.paper
        self.desk = dict(see=lay(p["see"][0], T + 1, size), memory=lay(p["memory"], size), was=lay(p["was"], size), floats=lay(p["floats"][0], T, size), longs=lay(p["longs"][0], T, size),
                         aims=torch.zeros(T, size, 3, device=self.dev), notes={k: lay(x, size) for k, x in p["notes"].items() if "keys" not in k}, dials=torch.ones(4, device=self.dev),
                         **(dict(sight=lay(p["sight"][0], T, size)) if self.a.eyes else {}))
        self.quiet()
        for _ in range(2):
            self.study()
        torch.cuda.synchronize()
        record = torch.cuda.CUDAGraph()
        with torch.cuda.graph(record, stream=self.slow):
            stat = self.study()
        self.opt.zero_grad(set_to_none=False)
        self.piece = record, stat, self.meaning

    def learn(self):
        """The oldest round, which nobody plays any more, is studied piece by piece. It stops after each: whoever calls goes on when the card is through with it."""
        a, T, n, r, paper = self.a, self.a.span, self.n, self.closed_rounds % 2, self.paper
        self.closed_rounds += 1
        self.rounds += 1
        if self.piece is None or self.piece[2] is not self.meaning:
            self.start_study()
        with torch.no_grad():
            roll, then = named(paper["floats"][r, :, :n], self.floats), named(paper["floats"][1 - r, 0, :n], self.floats)
            roll["pay"][T], roll["end"][T] = then["pay"], then["end"]
            value = torch.cat([roll["value"][:T], then["value"][None]])
            adv = torch.zeros(T + 1, n, device=self.dev)
            for t in reversed(range(T)):
                go = 1 - roll["end"][t + 1]
                adv[t] = roll["pay"][t + 1] + a.gamma * go * value[t + 1] - value[t] + a.gamma * a.lam * go * adv[t + 1]
            adv, on = adv[:T], roll["on"][:T]
            ret = adv + value[:T]
            x = torch.stack([(ret ** 2 * on).sum(), on.sum(), (adv * on).sum(), (adv ** 2 * on).sum()])
            dist.all_reduce(x)
            yield
            x[1].clamp_(min=1)
            self.scale = max(0.3, float((0.99 * self.scale ** 2 + 0.01 * (x[0] / x[1]).item()) ** 0.5)) if self.rounds > 20 else max(0.3, float((x[0] / x[1]) ** 0.5))
            mean = x[2] / x[1]
            adv = (adv - mean) / ((x[3] / x[1] - mean ** 2).clamp(min=1e-8).sqrt() + 0.02)
            sheet = dict(see=paper["see"][r], memory=paper["memory"][r], was=paper["was"][r], floats=paper["floats"][r, :T], longs=paper["longs"][r, :T],
                         aims=torch.stack([adv, ret / self.scale, value[:T] / self.scale], -1), notes={k: z[r] for k, z in paper["notes"].items() if "keys" not in k},
                         **(dict(sight=paper["sight"][r, :T]) if a.eyes else {}))
        lead, size, sums, record = a.follow * 0.5 ** (self.rounds / a.half) if self.guide else 0.0, n // a.pieces, [], self.piece[0]
        dials = torch.tensor([[new, 1 - min(lead, 1), lead, a.idle if lead < 0.5 else 0] for new in (0, 1)], device=self.dev)
        for epoch in range(a.epochs + a.study * bool(self.old)):
            order, new = torch.randperm(n, device=self.dev), epoch < a.epochs
            for step in range(a.steps):
                for k in range(a.pieces // a.steps):
                    c = order[(step * a.pieces // a.steps + k) * size:][:size]
                    with torch.no_grad():
                        for name, z in (sheet if new else self.old[self.rng.integers(len(self.old))]).items():
                            for one, there in [(z, self.desk[name])] if name != "notes" else [(z[q], self.desk[name][q]) for q in z]:
                                torch.index_select(one, 0 if name in ("memory", "was", "notes") else 1, c, out=there)
                        self.desk["dials"].copy_(dials[int(new)])
                    record.replay()
                    if new:
                        sums.append(self.piece[1].clone())
                    yield
                flat = torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), device=self.dev) for p in self.params])
                dist.all_reduce(flat)
                flat /= dist.get_world_size()
                flat *= (a.leash / (flat.norm() + 1e-6)).clamp(max=1)
                for p, x in zip(self.params, flat.split([p.numel() for p in self.params])):
                    if p.grad is not None:
                        p.grad.copy_(x.view_as(p))
                self.opt.step()
                self.opt.zero_grad(set_to_none=False)
                yield
            if epoch == a.epochs - 1:
                late = {k: {q: x.clone() for q, x in z.items()} if k == "notes" else z.clone() for k, z in sheet.items()} if a.shelf and self.rounds % a.apart == 0 else None
                yield
                self.clear(r)
        if late:
            self.old.append(late)
        stat = torch.stack(sums).mean(0)
        dist.all_reduce(stat)
        yield
        stat = (stat / dist.get_world_size()).tolist()
        for group in self.opt.param_groups:
            if self.guide and lead > 0.5:
                group["lr"] = a.rate * 1.5
            elif stat[0] > 2 * a.kl:
                group["lr"] = max(group["lr"] / 1.5, 1e-5)
            elif stat[0] < a.kl / 2:
                group["lr"] = min(group["lr"] * 1.1, a.rate * 3)
        self.stats = dict(zip(("kl", "explained", "spread", "far", "match", "found", "true", "known", "feels_hurt", "feels_hit", "off_teacher", "finds", "by_chance", "sure", "sure_of_none"), stat)) | dict(lr=group["lr"], scale=self.scale)
        self.report()

    @torch.no_grad()
    def clear(self, r):
        """These tables are free for the next round. Whatever nobody writes there stays empty."""
        with torch.cuda.stream(self.fast):
            x = named(self.paper["floats"][r], self.floats)
            for k in ("on", "first", "woke", "pay"):
                x[k].zero_()
            x["end"].fill_(1)
            self.scale_t.fill_(self.scale)
        self.open_rounds += 1
        waits, self.waits = self.waits, []
        for i in waits:
            self.begin(i)

    def start_play(self):
        a, n, dev, T, both = self.a, self.n, self.dev, self.a.span, self.memory.shape[1]
        self.scale_t, self.played_here = torch.ones((), device=dev), 0
        self.dealt, self.tip_was = np.zeros(n), np.zeros(n, np.int64)
        self.due, self.key_due, self.fact_due = np.zeros((n, 2), np.int64), torch.zeros(n, both, dtype=torch.half, device=dev), np.zeros((n, 5), np.float32)
        self.is_fight, self.is_room, self.columns = torch.tensor(self.fights, device=dev), torch.tensor(self.rooms, device=dev), [torch.tensor(k, device=dev) for k in (SEEN, BROAD, EYED)]
        self.sought = torch.zeros(n + 1, 2, dtype=torch.long, device=dev)  # what each one wants, and how long ago that was in the picture
        self.back_there = 6 * torch.tensor([0.87, 0.0, -0.5, 0.87, 0.0, -0.5, 0.87, -0.17, -0.5], device=dev)
        self.place = np.repeat(np.arange(2 + KEPT)[:, None], n, 1)  # where each of a pupil's sleeping moments really lies
        self.some = SECRETS[1:] if self.games == ["duel"] else [k for k in SAID if k.endswith(" only") and k not in NEVER]
        # what is played goes onto paper: two rounds of it, one that is written and one that is studied
        self.floats = dict(logp=1, value=1, pay=1, end=1, on=1, first=1, woke=1, fact=5, event=6, truth=96) | (dict(shown=S + L + B) if self.guide else {})
        self.longs = dict(act=3, last=3, goal=1, plays=1, thing=1)
        m, table = n + 1, lambda *shape, **kind: torch.zeros(2, *shape, device=dev, **kind)
        self.paper = dict(floats=table(T + 1, m, sum(self.floats.values())), longs=table(T + 1, m, sum(self.longs.values()), dtype=torch.long), memory=table(m, a.size), was=table(m, a.size),
                          see=table(T + 1, m, 120, 160, 3, dtype=torch.uint8) if a.eyes else table(T + 1, m, self.net.eyes[0].in_features), sight=table(T + 1, m, 8, 11, dtype=torch.int32),
                          notes={k: table(m, *x.shape[1:], dtype=x.dtype) for k, x in self.notes.items()} | {k: table(m, NOTES, net.key.out_features) for k, net in (("keys", self.net), ("guide_keys", self.guide)) if net})
        self.screen = torch.zeros(CROWDS[-1], 120, 160, 3, dtype=torch.uint8, device=dev)
        self.screens, self.pictures = list(self.screen), list(self.rgb)  # on the card, and where the games draw them
        self.rows_, self.said_ = torch.zeros(CROWDS[-1], 11 + 5 + 6 + 96 + 1).pin_memory(), torch.zeros(CROWDS[-1], 3 + 4).pin_memory()  # to the card and back
        self.shown_, self.sights = torch.zeros(CROWDS[-1], 8, 11, dtype=torch.int32).pin_memory(), torch.zeros(CROWDS[-1], 8, 11, dtype=torch.int32, device=dev)
        self.rows, self.said, self.shown, self.turns = self.rows_.numpy(), self.said_.numpy(), self.shown_.numpy(), {}
        self.late, self.looked = self.rng.integers(3, size=n), 0.0
        self.follow_up()
        for many in CROWDS:
            self.record(many)

    @torch.no_grad()
    def follow_up(self):
        """The one that plays gets what the one that learns has learned until now"""
        torch._foreach_copy_(list(self.actor.parameters()), self.params)

    def play(self, least=24):
        """Whoever has played since the last look gets the next pad"""
        y = self.yards
        self.look_up()
        some = np.concatenate([self.aside, y.look(least)])
        some = some[np.argsort(self.step[some], kind="stable")]  # whoever is behind goes first
        self.aside, some = some[CROWDS[-1]:], some[:CROWDS[-1]]
        self.turn(some)
        born = np.flatnonzero((y.slot["ready"] == 1) & ~self.on)
        s = y.slot
        s["stick"][born], s["look"][born], s["buttons"][born], s["late"][born], s["blind"][born] = 0, 0, 0, self.late[born], not self.a.eyes
        self.on[born], y.next[born] = True, True
        y.send(self.step)
        if time.monotonic() - self.looked > 2:
            self.looked = time.monotonic()
            for i in [*y.lost(), *(i for i in np.flatnonzero(~self.on & (y.slot["ready"] == 0) & (self.looked - y.since > 120)) if i not in self.waits)]:
                self.redo[i] = []
                self.begin(i)
        if not y.out.any():
            time.sleep(0.0005)

    def through(self):
        """Nobody plays in the oldest round any more, and what came of its last step is known"""
        there = self.step[self.on & ~self.fresh]
        return len(there) > 0 and there.min() > (self.closed_rounds + 1) * self.a.span

    def run(self):
        a = self.a
        self.start_play()
        for i in range(self.n):
            self.tries[i] = a.tries
            self.begin(i)
        while (self.yards.slot["ready"] == 1).sum() < 0.9 * self.n:  # the first round begins with nearly all of them
            self.yards.look(0)
            time.sleep(0.01)
        lesson, self.piece, mark, self.stop = None, None, None, False
        self.start = self.told_at = time.time()
        while not self.stop:
            self.play()
            if lesson is None and self.through():
                lesson = self.learn()
            if lesson is not None and (mark is None or mark.query()):
                self.follow_up()
                self.slow.wait_stream(self.fast)
                with torch.cuda.stream(self.slow):
                    lesson = None if next(lesson, a) is a else lesson
                    mark = self.slow.record_event()
        self.pool.shutdown()
        if self.rank == 0:
            self.keep()
        self.yards.close()

    def report(self):
        """After every 32 rounds: how all schools do"""
        a = self.a
        if self.rounds % 32 == 0:
            x = torch.tensor([self.played_here], device=self.dev, dtype=torch.float64)
            dist.all_reduce(x)
            rows = [None] * dist.get_world_size()
            dist.all_gather_object(rows, self.ended)
            won = [r[2] == 2 for r in sum(rows, []) if self.fights[r[5]]]
            if len(won) > 50:  # fights grow with the skill of the whole school
                self.level = float(np.clip(self.level + a.climb * np.clip(np.mean(won) - 0.5, -0.25, 0.25), 0, 2))
            now, self.played_here, self.ended = time.time(), 0, []
            self.played += int(x)
            if self.rank == 0:
                self.say(x.item() / (now - self.told_at), sum(rows, []), now - self.start)
            self.told_at = now
            self.deaths = getattr(self, "deaths", 0) + sum(not w for w in won)
            stop = torch.tensor([(self.home / "STOP").exists() or now - self.start > a.hours * 3600 or bool(a.deaths and len(won) > 50 and np.mean(won) > a.deaths / 100)], device=self.dev, dtype=torch.uint8)
            dist.broadcast(stop, 0)
            self.stop = bool(stop)
        if self.rounds % 128 == 0 and self.rank == 0 and not self.stop:
            self.keep()

    def keep(self):
        torch.save(dict(net=self.net.state_dict(), opt=self.opt.state_dict(), rounds=self.rounds, played=self.played, level=self.level, a=vars(self.a)), self.home / "tmp.pt")
        os.replace(self.home / "tmp.pt", self.home / "last.pt")

    def say(self, speed, lives, seconds):
        row = dict(seconds=round(seconds), level=round(self.level, 3), rounds=self.rounds, played=self.played, speed=round(speed), lives=len(lives),
                   **{k: float(f"{v:.3g}") for k, v in self.stats.items()})
        if self.passed:  # mistakes lived again: how many, and how many went well then
            row["redone"], row["went_well"], self.passed = len(self.passed), round(float(np.mean(self.passed)), 3), []
        if self.obeyed:  # in the playrooms: how often the first thing it came to after a wish was the one named, how often that would be so by chance; elsewhere: errands, how many it did
            x, self.obeyed = np.array(self.obeyed, float), []
            (asked, right, luck, *_), (*_, sent, back) = (x[x[:, 0] == k, 1:].sum(0) for k in (1, 0))
            row["asked"], row["obeyed"], row["luck"] = int(asked), round(right / max(asked, 1), 3), round(luck / max(asked, 1), 3)
            row["errands"], row["done"] = int(sent), round(back / max(sent, 1), 3)
        x = np.array(lives, float).reshape(-1, 7)
        if len(self.games) > 2:  # of each game: lives, share of the game done, steps done in a life
            played = {g: x[[self.games[int(k)].split(":")[0] == g for k in x[:, 5]]] for g in dict.fromkeys(g.split(":")[0] for g in self.games) if g not in FIGHTS}
            row["games"] = {g: [len(q), round(float(q[:, 3].mean()), 3), round(float(q[:, 6].mean()), 2)] for g, q in played.items() if len(q)}
            row["steps"], row["share"] = (round(float(np.mean([v[j] for v in row["games"].values()])), 4) if row["games"] else 0 for j in (2, 1))
        x = x[self.fights[x[:, 5].astype(int)]]
        if len(x):
            row["deaths"] = getattr(self, "deaths", 0) + int((x[:, 2] != 2).sum())
            row["won"], row["took"], row["age"] = round(float((x[:, 2] == 2).mean()), 3), round(float(x[:, 3].mean()), 3), round(float(x[:, 4].mean()) / 10, 1)
            for told in (0, 1):  # share won, and share of the foe's life taken, at the first, second ... try
                of = lambda k: x[(x[:, 1] == told) & (x[:, 0] == k)]
                row["told_took" if told else "own_took"] = [round(float(of(k)[:, 3].mean()), 3) if len(of(k)) > 3 else -1 for k in range(self.a.tries)]
                row["told" if told else "own"] = [round(float((x[(x[:, 1] == told) & (x[:, 0] == k), 2] == 2).mean()), 2) if ((x[:, 1] == told) & (x[:, 0] == k)).sum() > 3 else -1 for k in range(self.a.tries)]
        with open(self.home / "school.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


def main(rank, a):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(a.port))
    torch.cuda.set_device(a.cards[rank])
    dist.init_process_group("nccl", rank=rank, world_size=len(a.cards))
    room = Room(rank, a)
    for p in room.params:
        dist.broadcast(p.data, 0)
    dist.barrier()
    room.run()
    dist.destroy_process_group()


def options():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    for key, x in dict(pupils=1024, span=32, size=512, epochs=2, steps=4, pieces=8, seed=1, port=29512, tries=6, foes=0, longest=1200, ago=3, first=0, last=64, eyes=0, sense=0, only=-1, deaths=0, long=900, redo=0, shelf=0, study=0, apart=4, rooms=0).items():
        p.add_argument(f"--{key}", type=int, default=x)
    for key, x in dict(rate=3e-4, gamma=0.99, lam=0.95, clip=0.2, idle=0.004, leash=0.5, kl=0.012, hours=0.9, told=0.5, hard=-1.0, match=0.5, tell=0.1, deal=4.0, pain=2.0, win=2.0, lose=1.0, follow=1.0, half=250.0, level=0.0, climb=0.15, fights=0.25, playing=0.0, find=1.0).items():
        p.add_argument(f"--{key}", type=float, default=x)
    p.add_argument("--cards", type=int, nargs="+", default=[2])
    p.add_argument("--games", nargs="+", default=["duel"], help="names, or all")
    p.add_argument("--teacher", default="", help="a run that learned the school from numbers")
    p.add_argument("--engine", default="runs/lab/worlds/20261223/engine/yardgodot_fleet")
    return p


if __name__ == "__main__":
    a = options().parse_args()
    a.home = str(ROOT / "runs/lab/reflex" / a.name)
    Path(a.home).mkdir(parents=True, exist_ok=True)
    (Path(a.home) / "STOP").unlink(missing_ok=True)
    mp.spawn(main, (a,), len(a.cards))
