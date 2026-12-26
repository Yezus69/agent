"""The coach: a language model looks at pictures of the beginner's own play and says what they show.

It never sees the game while it runs and never says what to press. From its answers a small head on DINOv3 learns to name
situations by itself, thousands of times a second; the order of the situations on the way to a goal is the coach's too.
Every round it is shown the newest looking pictures of the fleet, and the moments that were just paid, so that a mistake
of the head is found and corrected while it is still cheap."""
import argparse
import copy
import json
import os
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from reflex.games import game
from reflex.mind import ask
from reflex.learn import OVER, Way
from reflex.net import NAMES
from reflex.replay import Replay
from reflex.sense import SEEN, Head, Reader, eyes, gist, grown, prepare

ROOT = Path(__file__).resolve().parents[1]
ROLE = """You are the coach of a beginner who learns a video game by playing it thousands of times. You are shown pictures of the beginner's own play and
say what they show. You never say which buttons to press. Answer with JSON only, no other text."""
WHAT = """A SITUATION is a place (a room, a recognisable part of a course) or a moment that matters (a menu, a text box, holding something, losing a life). It
does not matter which way the character faces or what small thing he does there, unless the description of a situation says that it does."""
EYE = """While the beginner plays, nobody but a small eye looks at his pictures and pays him for the names on the way. It sees 160 x 112 dots: it knows places, big things, colours, how
near something is, and whether a box with text is open. It cannot read writing or numbers, and a counter or a clock tells it nothing. Names that differ only in such things
it mixes up, and then he is paid by chance: map them to one name ("same"), and let the game itself be the proof (what it shows only after a success).
What it mixes up most often now, on pictures it had not learned from:
{mixed}"""
WAY = """{brief}

THE GOAL NOW: {goal}

{what}
{eye}
The situations named so far, with the number of pictures seen of each:
{names}
{others}The way to this goal as you wrote it last: {way}
How many of the last tries came to each place that is paid now: {reach}
He has practised this way for {old} minutes; for {idle} minutes he has not come any further on it.
Names on it that the eye does not see in most of the lives that came to the end (passed too fast, or not to be told from others), and that are not paid: {blind}

Below, after the pictures of the names, stand sheets of his latest tries. Each sheet is one try in order, 3 seconds from picture to picture, up to its end; a name in
yellow is what was paid at about that moment. Look at them first of all: where does he really go, what does he do there, what stops him? A name may have been paid at
a place that does not lead on (a dead end, a slope he slides down, another area that looks alike); then he goes there again and again.

Answer these things.
"stops": in one or two sentences what really stops him now, from the sheets.
"choice": if the goal leaves a choice, take what this beginner gets soonest: he finds every step only by trying, so few steps from where he already comes
regularly, few exact moves in a row, and every step to be seen in a single picture. Say in one sentence what you chose and why, and keep to an earlier choice
unless the numbers say that it was wrong: if he has not come any further for more than half an hour, however you divided the steps, another choice will bring him to the goal sooner.
"same": look at the pictures. If two names mean the same place or moment, or cannot be told apart in a single picture, map the one to drop to the one to
keep. Places that a good player does not pass need no fine names either: map them to one broad name for each area (put that name into "more" if it is missing).
"more": the situations that are not in the list yet and that the beginner will pass on the way to the goal. For each a short name and "looks": one sentence
on what a single picture of it shows, precise enough that it cannot be mixed up with its neighbours. A name of the list with a better "looks" may stand here too.
"way": the situations on the way from the start of the game to the goal, by name, in the order in which a good player passes them. Each must be clearly
different from its neighbours in a single picture; about 2 to 5 seconds of good play apart, for the beginner finds the next one only by trying; leave names
alone that most tries reach, he has learned to go by them; for every name in "way" that is not in the list there must be an entry in "more"; nothing that a
good player would not pass; every place on the way that already has pictures belongs into it. Where something has to
be done several times, repeat it, with what lies between. The last one is the picture that proves that the goal is reached.
"wishes": for every name in "way" the errand that brings him there from the place before it, as you would tell it to a small child who stands in that earlier picture: a verb and
a thing. The verb is one of: go, take, strike, throw, open, push, use, climb, jump on, look at. The thing is what he can SEE there and has to go for or act on, in two to four plain
words with its colour or shape ("yellow star", "wooden double door", "purple plant monster", "glowing blue portal"); never a name out of the list, never a place he cannot see yet.
"must": the names of the way that cannot be left out, above all what sets this goal apart from others whose ways lead through the same places (whoever he has to speak to, what has to be
won or opened first). What stands behind such a name is not paid before it was seen; without them he would be paid for reaching an old goal once more. Only what stays in
view for some seconds: a menu or a picture that he may pass in one second would stop him for good.
"divided": names whose pictures show more than one place, for example the right one and a dead end that looks alike, or that he is paid for at the wrong place. Their
pictures will be named anew: put finer names for all these places into "more" (a dead end too, saying in "looks" how to tell it), and only those that lead on into "way".
"lost": the situations that mean that this try is over: losing a life, thrown out of the course.
{{"stops": "...", "choice": "...", "same": {{"dropped_name": "kept_name"}}, "more": [{{"name": "short_name", "looks": "..."}}], "way": ["name", "name"], "wishes": {{"name": ["verb", "thing"]}}, "must": ["name"], "lost": ["name"], "divided": []}}"""
OTHERS = """The ways to other goals, which he has learned or practises at the same time. Their names are in use: neither drop nor divide them. Where this way leads through the same
places, use the same names; he knows already how to get along there.
{ways}
"""
COUNTER = """{brief}

{ask} Look at the picture and answer with the number alone: {{"number": 0}}"""
STUCK = """
THE BEGINNER IS STUCK. Thousands of tries reach "{here}", hardly any reaches "{there}". The step between them is too big for somebody who has to find out by
himself. The pictures below show what he sees in "{here}". Divide it: put into "more" two to four finer situations that lead from its beginning to
"{there}", each clearly closer than the one before, each to be told from the others by a single picture (what is near, how large a landmark looks, what
is under his feet), and put them into "way" in place of "{here}". Put "{here}" into "divided": its pictures will be named anew with the finer names."""
BRIDGE = """{brief}

{what}
{eye}
The situations named so far:
{names}

In one life he goes for one goal after the other. When he has reached "{before}" he stands at "{place}". The way to his next goal ({goal}) is known to him only from its beginning:
{way}
Coming from "{place}" he joins it at "{first}", or somewhere behind that. Hardly any try finds there: {share} of 100. Each sheet shows such a try, one second from picture to picture, from the
moment in which he sets out; under a picture stands the name that the eye gives it.
{tried}
"stops": in one or two sentences what he does there and what he ought to do.
"bridge": the one to six situations that a good player passes from "{place}" until he is on that way, in order, both ends left out. He is paid for each once, when he comes to it for the first time,
and learns nothing where no try ever comes to the next one. So the first must be a place that some of these tries do reach and that already leads away from where he stands, even if he passed it on his
way in; the next is what he sees as soon as he has turned to the right side; then the exit or the path near by. Each must be clear in a single picture and one or two seconds of good play apart.
"more": for every name in "bridge" that is not in the list a short name and "looks", one sentence on what a single picture of it shows. A name of the list with a better "looks" may stand here too.
"wishes": for every name in "bridge" the errand that brings him there from the place before it, as told to a small child who stands in that earlier picture: a verb (go, take, strike, throw, open, push,
use, climb, jump on, look at) and the thing he can SEE there and has to go for, in two to four plain words with its colour or shape ("wooden door", "red carpet stairs").
{{"stops": "...", "bridge": ["name"], "more": [{{"name": "short_name", "looks": "..."}}], "wishes": {{"name": ["verb", "thing"]}}}}"""
NAME = """{brief}

{what}
The situations named so far:
{names}

There follow {n} pictures from different tries. For each say in a few words what you see (where he is, what is around, what is written), then the name of the
situation: the closest one that is true. Make a new name only for a room, a part of a course or a moment that is really missing in the list and will come
again; then give a short name and "looks", one sentence on what a single picture of it shows, precise enough that it cannot be mixed up with the others. If a
picture does not show enough to tell, the name is "unclear".
[{{"picture": 1, "sees": "...", "name": "..."}}, {{"picture": 2, "sees": "...", "name": "...", "looks": "only for a new name"}}]"""


HUNT = """{brief}

These next steps of the beginner have hardly been seen yet:
{steps}
Each of the {n} sheets shows 24 numbered pictures from different tries, taken where such moments may happen. Look at every single one. Which pictures show
one of these situations? Name none rather than a wrong one.
{{"found": [{{"picture": 17, "name": "..."}}]}}"""


FEW = 16  # with fewer pictures the head does not know a place well


class Shelf:
    """Arrays of one shape in a file that only grows: thousands of pictures without holding them in memory"""

    def __init__(self, path, shape, kind, dev):
        self.path, self.shape, self.kind, self.dev, self.on = path, shape, np.dtype(kind), dev, None
        self.each = int(np.prod(shape)) * self.kind.itemsize
        path.touch()

    def __len__(self):
        return self.path.stat().st_size // self.each

    def __getitem__(self, j):
        return np.fromfile(self.path, self.kind, self.each // self.kind.itemsize, offset=j * self.each).reshape(self.shape)

    def append(self, x):
        with open(self.path, "ab") as f:
            f.write(np.ascontiguousarray(x, self.kind).tobytes())

    def cut(self, n):
        os.truncate(self.path, n * self.each)

    def card(self):
        """All of them on the graphics card"""
        have = 0 if self.on is None else len(self.on)
        if have < len(self):
            new = torch.from_numpy(np.fromfile(self.path, self.kind, offset=have * self.each).reshape(-1, *self.shape)).to(self.dev)
            self.on = new if self.on is None else torch.cat([self.on, new])
        return self.on


class Route:
    """The way to one goal: from power-on, with the save that the goal before it left behind"""

    def __init__(self, goal, save=None, after=-1, number=0):
        self.goal, self.save, self.after, self.number = goal, save, after, number  # number: how many goals the save holds
        self.way, self.must, self.lost, self.choice, self.steps = [], [], [], "", []
        self.proof = []  # names on the way without which somebody came to its end and had not reached the goal
        self.saved, self.done = False, False  # somebody came to its end and saved; most tries do, and the way stays as it is
        self.wish = {}  # what to tell him for each name on the way: "take: yellow star"
        self.blind = set()  # names on it that the eye did not see in most of the lives that came to its end
        self.front, self.asked, self.planning = [0, time.time()], 0.0, None
        self.bridge, self.built, self.building = [], 0.0, None  # the places that lead from the end of the way before onto this one
        self.begun, self.far = time.time(), [0, time.time()]  # since when it is practised; how many places of it he passes at most, and since when
        self.grew = [None, 0.0, time.time()]  # the paid steps, how much of them the tries manage, and when that last grew


class Coach:
    def __init__(self, a):
        self.a, self.home, self.dev = a, ROOT / "runs/lab/reflex" / a.name, f"cuda:{a.card}"
        self.game = game(a.game)
        self.brief = self.game.booklet
        self.home.mkdir(parents=True, exist_ok=True)
        self.names, self.looks, self.routes = ["unclear"], ["the picture does not show enough to tell where he is"], [Route(a.goal)]
        self.label, self.head, self.mixed = [], None, []
        self.right, self.dollars, self.asked, self.round, self.number, self.count = {}, 0.0, 0, 0, [], 0
        self.pool = ThreadPoolExecutor(12)
        if (self.home / "coach.pt").exists():
            s = torch.load(self.home / "coach.pt", weights_only=False)
            for k, v in s.items():
                setattr(self, k, v)
            for r in self.routes:
                r.__dict__ = Route(r.goal).__dict__ | r.__dict__
        if (self.home / "sense.pt").exists():
            head = torch.load(self.home / "sense.pt", map_location=self.dev, weights_only=True)["head"]
            self.head = Head(len(head["whole.weight"])).to(self.dev)
            self.head.load_state_dict(head)
        self.tokens = Shelf(self.home / "tokens.bin", (5 + SEEN[0] // 16 * (SEEN[1] // 16), 384), np.float16, self.dev)
        self.small = Shelf(self.home / "small.bin", (120, 160, 3), np.uint8, self.dev)
        self.tokens.cut(len(self.label)), self.small.cut(len(self.label))
        cores = {"home": self.home} | ({"boot": a.cpus, "play": a.cpus} if a.cpus else {})
        self.camera, self.lens = Replay(a.game, f"/dev/shm/reflex_{a.name}_camera", 16, **cores), Replay(a.game, f"/dev/shm/reflex_{a.name}_lens", 2, (160, 120), **cores)
        self.eyes, self.reader, self.named, self.flat = eyes(self.dev), Reader(self.dev), [], torch.zeros(0, 384, device=self.dev)

    def keep(self):
        s = {k: getattr(self, k) for k in ("names", "looks", "label", "mixed", "right", "dollars", "asked", "round", "number", "count")}
        routes = [copy.copy(r) for r in self.routes]
        for r in routes:
            r.planning = r.building = None
        torch.save(s | dict(routes=routes), self.home / "coach.tmp")
        os.replace(self.home / "coach.tmp", self.home / "coach.pt")

    def list(self, count=False):
        many = Counter(self.label)
        return "\n".join(f"- {n}: {l}" + (f" ({many[i]})" if count else "") for i, (n, l) in enumerate(zip(self.names, self.looks)) if l)

    # ---------------------------------------------------------------- the way to the goal
    def sheets(self, route, many=6, every=3.0, long=24):
        """Whole tries as sheets of pictures: the last ones that came as far as most do and further"""
        try:
            rows = [x for x in torch.load(self.home / "whole.pt", weights_only=False) if x["star"] == self.routes.index(route)]
        except (OSError, RuntimeError):
            return []
        if not rows:
            return []
        rows = sorted(rows[-32:], key=lambda x: -x["far"])
        rows = [rows[k] for k in np.unique(np.linspace(0, len(rows) - 1, many).astype(int))]
        gap = int(every * 10)
        out = []
        for x, pictures in zip(rows, self.camera.draw(rows, keep=[k * gap for k in range(long)])):
            n, tiles = len(x["pads"]), []
            for k, p in enumerate(pictures):
                t = n - (len(pictures) - 1 - k) * gap
                im = Image.fromarray(p).resize((256, 192))
                paid = [self.names[y % NAMES] for y, at in x["when"].items() if t - gap < at <= t and y % NAMES < len(self.names)]
                pen = ImageDraw.Draw(im)
                pen.text((3, 3), f"{t / 10:.0f}s", fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
                pen.text((3, 176), " + ".join(paid)[:42], fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
                tiles.append(np.asarray(im))
            tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 8)
            out.append(np.concatenate([np.concatenate(tiles[r:r + 8], 1) for r in range(0, len(tiles), 8)]))
        return out

    def lives(self, route, many, what="reach"):
        """What the learner wrote about whole tries on this way lately -> [(how many tries, the share that came to each step, or to the end), ...], the steps"""
        k = self.routes.index(route)
        try:
            rows = [json.loads(r).get("stars", []) for r in (self.home / "learn.jsonl").read_text().splitlines()[-many:]]
            steps = json.loads((self.home / "ladder.json").read_text())["stars"][k]["steps"]
        except (OSError, ValueError, IndexError):
            return [], []
        rows = [r[k] for r in rows if len(r) > k and r[k]["tries"] and r[k].get("steps", steps) == steps]  # the shares belong to the way as it was then
        return [(r["tries"], r["won"] if what == "won" else np.array((r["reach"] + [0.0] * 128)[:128])) for r in rows], steps

    def reached(self, route):
        rows, steps = self.lives(route, 12)
        if not rows:
            return "nothing known yet"
        came = sum(n * x for n, x in rows) / sum(n for n, _ in rows)
        return ", ".join(f"{self.names[i]} {100 * came[k]:.0f}%" for k, i in enumerate(steps))

    def used(self, but=None):
        """The names that stand on some other way"""
        return {i for r in self.routes for i in (r.way + r.lost) * (r is not but) + r.bridge}

    def found(self, route):
        """Those who come to this way straight from the goal before: -> how many of 100 find onto it, and out of how many tries"""
        try:
            rows = [json.loads(r).get("over", {}).get(str(self.routes.index(route))) for r in (self.home / "learn.jsonl").read_text().splitlines()[-48:]]
        except (OSError, ValueError):
            return 0.0, 0
        rows = [r for r in rows if r and r["tries"] and r["steps"] == rows[-1]["steps"]] if rows and rows[-1] else []
        many = sum(r["tries"] for r in rows)
        return sum(r["tries"] * (r["reach"] + [0.0] * 128)[r["own"] - 1] for r in rows) / max(many, 1), many

    def build(self, route, share):
        """Ask for the bridge from the end of the way before onto this one"""
        k, old = self.routes.index(route), self.routes[route.after]
        rows = [x for x in torch.load(self.home / "whole.pt", weights_only=False) if x["star"] == OVER + k][-6:]
        way = Way(1)
        way.load(json.loads((self.home / "ladder.json").read_text())["stars"])
        first = int(way.steps[OVER + k, way.own[OVER + k] - 3])
        parts = [BRIDGE.format(brief=self.brief, what=WHAT, eye=EYE.format(mixed="\n".join(self.mixed)), names=self.list(), before=old.choice or old.goal, place=self.names[old.steps[-1]], goal=route.choice or route.goal,
                               way=" > ".join(self.names[i] for i in route.steps), first=self.names[first], share=round(100 * share), tried="{tried}")]
        for i in (old.steps[-1], first):
            own = [j for j, y in enumerate(self.label) if y == i][-2:]
            parts += [f"{self.names[i]}:"] + [torch.load(self.home / "seen" / f"{self.number[j]:05d}.pt", weights_only=False)["rgb"] for j in own]
        seen = Counter()
        for x in rows:
            long = max(1, min(24, (len(x["pads"]) - x["born"]) // 10))
            big, small = (camera.draw([x], keep=[10 * j for j in range(long)])[0] for camera in (self.camera, self.lens))
            told, pictures = self.tell(small), []
            seen.update(set(told) - {None})
            for p, y in zip(big, told):
                im = Image.fromarray(p).resize((256, 192))
                ImageDraw.Draw(im).text((3, 178), self.names[y] if y else "?", fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
                pictures.append(np.asarray(im))
            pictures += [np.zeros_like(pictures[0])] * (-len(pictures) % 8)
            parts += ["A try:", np.concatenate([np.concatenate(pictures[r:r + 8], 1) for r in range(0, len(pictures), 8)])]
        parts[0] = parts[0].replace("{tried}", f"In {len(rows)} such tries the eye saw: " + (", ".join(f"{self.names[y]} in {n}" for y, n in seen.most_common(12)) or "nothing it knows") + ".")
        return self.pool.submit(ask, ROLE, parts, self.a.thinker, "medium", 300)

    def tell(self, pictures):
        """What the eye of today calls these small pictures; None where it is not sure"""
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            sure, name = self.head(self.eyes(prepare(torch.from_numpy(np.stack(pictures)).to(self.dev), SEEN)).last_hidden_state.float()).float().softmax(-1).max(-1)
        return [y if p > 0.45 else None for p, y in zip(sure.tolist(), name.tolist())]

    def stand(self, route, answer):
        x, cost = answer
        self.dollars += cost
        for m in x.get("more") or []:
            self.add(m["name"], m["looks"])
        route.bridge = [self.names.index(n) for n in x.get("bridge") or [] if n in self.names and self.looks[self.names.index(n)]][:6]
        for n, wish in (x.get("wishes") or {}).items():
            if n in self.names and isinstance(wish, list) and len(wish) == 2:
                route.wish[self.names.index(n)] = f"{wish[0]}: {wish[1]}"[:80]
        self.say(f"way {self.routes.index(route)}, coming from the goal before: {str(x.get('stops'))[:400]}; bridge: {' > '.join(self.names[i] for i in route.bridge)}")

    def plan(self, route, stuck=None):
        """Ask for the way to a goal, beside the naming. stuck: (situation, next one, pictures): the step between them is too big."""
        ways = [f"- {r.choice or r.goal}{' (learned)' if r.done else ''}: {' > '.join(self.names[i] for i in r.way)}" for r in self.routes if r is not route and r.way]
        parts = [WAY.format(brief=self.brief, goal=route.goal, what=WHAT, eye=EYE.format(mixed="\n".join(self.mixed)), names=self.list(True), others=OTHERS.format(ways="\n".join(ways)) if ways else "", reach=self.reached(route), old=round((time.time() - route.begun) / 60), idle=round((time.time() - route.far[1]) / 60), blind=", ".join(self.names[i] for i in route.blind) or "none",
                            way=(" > ".join(self.names[i] for i in route.way) or "none yet") + (f" ({route.choice})" if route.choice else ""))]
        parts.append("One or two pictures of each name, as they were named:")
        for i in range(1, len(self.names)):
            own = [j for j, y in enumerate(self.label) if y == i]
            for k, j in enumerate(own[-1:] if len(own) < 4 else [own[0], own[-1]]):
                parts += [f"{self.names[i]}:"] * (k == 0) + [torch.load(self.home / "seen" / f"{self.number[j]:05d}.pt", weights_only=False)["rgb"]]
        sheets = self.sheets(route)
        parts += [x for k, sheet in enumerate(sheets) for x in (f"Try {k + 1}:", sheet)]
        if stuck:
            here, there, pictures = stuck
            parts.append(STUCK.format(here=self.names[here], there=self.names[there]))
            parts += pictures
        def think():
            x, cost = ask(ROLE, parts, self.a.thinker, "medium", 300)
            told = {m["name"] for m in x.get("more") or []} | {n for n, l in zip(self.names, self.looks) if l} | set(x.get("same") or {})
            if open_ := [n for n in dict.fromkeys(x.get("way") or []) if n not in told]:  # names it used without saying what they look like
                more, extra = ask(ROLE, [f"{self.brief}\n\n{WHAT}\nYou wrote this way to the goal: {' > '.join(x['way'])}\nChosen: {x.get('choice')}\nThe situations known by now:\n{self.list()}\n\n"
                                         f"These names stand in your way without a description: {', '.join(open_)}. Describe each, in one sentence on what a single picture of it shows, precise enough that "
                                         'it cannot be mixed up with its neighbours: [{"name": "...", "looks": "..."}]'], self.a.thinker, "low", 120)
                x["more"], cost = (x.get("more") or []) + [m for m in more if m.get("name") in open_], cost + extra
            return x, cost
        return self.pool.submit(think)

    def take(self, route, answer):
        """-> the situations that were divided: their pictures must be named anew"""
        x, cost = answer
        self.dollars += cost
        route.choice = str(x.get("choice") or route.choice)[:400]
        others = {self.names[i] for i in self.used(route)}  # these stay as they are
        said = set()
        for m in x.get("more") or []:
            i = self.add(m["name"], m["looks"])
            if i and m["name"] not in others:  # also a name that was dropped before comes to life again
                self.looks[i] = str(m["looks"])
                said.add(i)
        same = {a: b for a, b in (x.get("same") or {}).items() if a in self.names and b in self.names and a not in (b, "unclear") and a not in others}
        for old, new in same.items():
            i, j = self.names.index(old), self.names.index(new)
            self.label = [j if y == i else y for y in self.label]
            self.looks[i] = ""  # the name keeps its number, but nobody uses it any more
        known = {n: i for i, n in enumerate(self.names) if self.looks[i]}
        way = [known[same.get(n, n)] for n in x.get("way") or [] if same.get(n, n) in known]
        if gone := [n for n in x.get("way") or [] if same.get(n, n) not in known]:
            self.say(f"in the way but never described: {gone}")
        if len(way) > 3:
            passed = route.way[:route.far[0] + 1]
            route.far[0] = max((way.index(i) for i in passed if i in way), default=0)  # counted in the places of the new way
            route.way = way
            route.lost, route.must = ([known[same.get(n, n)] for n in x.get(k) or [] if same.get(n, n) in known] for k in ("lost", "must"))
        for n, wish in (x.get("wishes") or {}).items():
            if same.get(n, n) in known and isinstance(wish, list) and len(wish) == 2:
                route.wish[known[same.get(n, n)]] = f"{wish[0]}: {wish[1]}"[:80]
        split = [known[n] for n in x.get("divided") or [] if n in known and n not in others]
        for i in split:
            if i not in said:
                self.looks[i] = ""
        self.say(f"way {self.routes.index(route)}: what stops him: {str(x.get('stops'))[:500]}; chosen: {route.choice}")
        self.say(f"way {self.routes.index(route)} now: {' > '.join(self.names[i] for i in route.way)}; must: {[self.names[i] for i in route.must]}; lost: {[self.names[i] for i in route.lost]}; divided: {[self.names[i] for i in split]}")
        return split

    def anew(self, split):
        """Pictures of a divided situation: as many as the coach can look at get their finer name, the others the name of the most alike of these."""
        old = [k for k, y in enumerate(self.label) if y in split]
        x = self.gists()
        far, chosen = torch.ones(len(x), device=self.dev), []
        for _ in range(min(64, len(old))):
            j = old[int(far[old].argmax())]
            chosen.append(j)
            far = torch.minimum(far, 1 - x @ x[j])
        folder, rows = self.home / "seen", []
        for j in chosen:
            rows.append(dict(why="anew", name=-1, new=0.0, at=-1, pads=[], truth=None, rgb=self.small[j], tokens=self.tokens[j],
                             big=torch.load(folder / f"{self.number[j]:05d}.pt", weights_only=False)["rgb"]))
        for k in old:
            self.label[k] = -1
        have = len(self.label)
        self.name(rows)
        if len(self.label) > have:
            alike = x[old] @ self.gists()[have:].T
            for k, j in zip(old, alike.argmax(1).tolist()):
                self.label[k] = self.label[have + j]

    def stuck(self, route):
        """The first step of the paid way that hardly any life makes, if that has not changed for some minutes."""
        rows, steps = self.lives(route, 12)
        here = min(int((sum(n * x for n, x in rows) / sum(n for n, _ in rows) > 0.02).sum()), len(steps)) if rows else 0
        at = steps[here - 1] if here else 0
        if (far := route.way.index(at) if at in route.way else 0) > route.far[0]:
            route.far = [far, time.time()]
        if at != route.front[0]:
            route.front = [at, time.time()]
        if not here or time.time() - route.front[1] < self.a.patience:
            return None
        route.front[1] = time.time()
        k = max((k for k, y in enumerate(route.way) if y == at), default=None)
        if k is None or k + 1 >= len(route.way):
            return None
        own = [j for j, y in enumerate(self.label) if y == at][-80:]  # the latest: from those who came furthest
        x, far, chosen = self.gists(), torch.ones(len(self.label), device=self.dev), []
        for _ in range(min(16, len(own))):
            j = own[int(far[own].argmax())]
            chosen.append(j)
            far = torch.minimum(far, 1 - x @ x[j])
        self.say(f"way {self.routes.index(route)}: stuck between {self.names[at]} and {self.names[route.way[k + 1]]}")
        return at, route.way[k + 1], [torch.load(self.home / "seen" / f"{self.number[j]:05d}.pt", weights_only=False)["rgb"] for j in chosen]

    def grows(self, route):
        """Does he still get further on this way? Then it stays as it is: to him a step with a new name is a new step, and he begins with it from nothing"""
        rows, steps = self.lives(route, 12)
        if rows:
            now = float(sum(n * x[:len(steps)].mean() for n, x in rows) / sum(n for n, _ in rows))
            if route.grew[0] != steps or now > route.grew[1] + 0.02:
                route.grew = [steps, now, time.time()]
        return time.time() - route.grew[2] < 3 * self.a.patience

    def add(self, name, looks):
        name = str(name).strip().replace(" ", "_")[:60]
        if name not in self.names and len(self.names) < NAMES - 6:
            self.names.append(name), self.looks.append(str(looks))
        elif name not in self.names:  # the list is full: the place of a name that nobody uses any more
            used = set(self.label) | self.used()
            free = [i for i, l in enumerate(self.looks) if i and not l and i not in used]
            if free:
                i = free[self.round % len(free)]
                self.names[i], self.looks[i], self.right[i] = name, str(looks), []
        return self.names.index(name) if name in self.names else 0

    # ---------------------------------------------------------------- naming pictures
    def choose(self, moments):
        """The most telling of all moments that came in: what was paid, what is rare, what looks new, what is seen at the front, a few of any kind."""
        by = {k: [m for m in moments if m["why"] == k] for k in ("paid", "rare", "new", "front", "cross", "any")}
        rng, out = np.random.default_rng(), []
        seen, used = Counter(self.label), self.used()
        for k, many in (("paid", 14), ("rare", 14)):
            rows = by[k]
            rng.shuffle(rows)
            looked = lambda m: len(self.right.get(m["name"], [])) if k == "paid" else seen[m["name"]] + 100 * (m["name"] not in used)
            rows.sort(key=looked)
            each = Counter()
            for m in rows:
                if each[m["name"]] < 4 and many:
                    out.append(m)
                    each[m["name"]] += 1
                    many -= 1
        rows = by["new"][-600:]
        if rows:
            x = torch.stack([torch.from_numpy(m["tokens"]) for m in rows]).to(self.dev).float()
            g = gist(x, self.means().mean(0) if self.tokens else x[:, 5:].mean((0, 1)))
            far = 1 - (g @ self.gists().T).max(1).values if self.tokens else torch.ones(len(g), device=self.dev)
            for _ in range(min(self.a.fresh, len(rows))):
                j = int(far.argmax())
                if far[j] < 0.12:
                    break
                out.append(rows[j])
                far = torch.minimum(far, 1 - g @ g[j])
        rng.shuffle(by["any"]), rng.shuffle(by["front"])
        return out + by["any"][:4] + [m for k, route in enumerate(self.routes) if not route.done for m in self.hunt(route, [m for m in by["front"] + by["cross"] if m["star"] % OVER == k])]

    def unseen(self, route, most=3):
        """The next steps of a way of which there are too few pictures to pay for them, first of all what cannot be left out"""
        many = Counter(self.label)
        last = next((i for i in reversed(route.way) if many[i] >= FEW and i not in self.used(route)), None)
        front = route.way.index(last) + 1 if last is not None else 0  # a step that comes again counts from its first time
        return list(dict.fromkeys(i for i in route.bridge + [i for i in route.way if i in route.must] + route.way[front:] if many[i] < FEW))[:most]

    def hunt(self, route, moments):
        """Looks through thousands of pictures from the front for the next steps, which nobody could be paid for so far: first a model that
        knows pictures and words by the coach's description, then the coach himself"""
        want = self.unseen(route)
        if not want or len(moments) < 24:
            return moments[:8]
        fits = self.reader.fits(np.stack([m["rgb"] for m in moments]), [self.looks[i] for i in want])
        best = list(dict.fromkeys(int(j) for k in range(len(want)) for j in (-fits[:, k]).argsort()[:144 // len(want)]))
        rows = [moments[j] for j in best[:len(best) // 24 * 24]]
        parts = [HUNT.format(brief=self.brief, steps="\n".join(f"- {self.names[i]}: {self.looks[i]}" for i in want), n=len(rows) // 24)]
        for a in range(0, len(rows), 24):
            tiles = []
            for b, m in enumerate(rows[a:a + 24]):
                im = Image.fromarray(m["rgb"]).resize((240, 180))
                ImageDraw.Draw(im).text((4, 3), str(a + b + 1), fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
                tiles.append(np.asarray(im))
            parts.append(np.concatenate([np.concatenate(tiles[r:r + 6], 1) for r in range(0, 24, 6)]))
        try:
            found, cost = ask(ROLE, parts, self.a.namer, "low")
            self.dollars += cost
            found = [(int(x["picture"]) - 1, x["name"]) for x in found["found"] if 0 < int(x["picture"]) <= len(rows)]
        except (RuntimeError, ValueError, KeyError, TypeError) as e:
            self.say(f"the search failed: {e!r:.200}")
            return moments[:8]
        self.say(f"searched {len(moments)} pictures for {', '.join(self.names[i] for i in want)}: {dict(Counter(n for _, n in found))}")
        return [rows[j] for j in dict.fromkeys(j for j, _ in found)][:20] + moments[-4:]

    def echo(self, m, y):
        """A lucky moment of a kind hardly seen before: the seconds before it are drawn again and named too, and the life goes back to the learner,
        who lives it again from its power-on and goes on from there"""
        ago = range(0, 32, 2)
        big, small = (camera.draw([m], keep=ago)[0] for camera in (self.camera, self.lens))
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            tokens = self.eyes(prepare(torch.from_numpy(np.stack(small)).to(self.dev), SEEN)).last_hidden_state.half().cpu().numpy()
        have = len(self.label)
        n = len(m["pads"])
        rows = [dict(m, why="echo", name=-1, rgb=a, big=b, tokens=t, pads=m["pads"][:n - (len(small) - 1 - k) * 2]) for k, (a, b, t) in enumerate(zip(small, big, tokens))]
        self.name(rows)
        when = [len(x["pads"]) for x, z in self.named if z == y]
        self.say(f"one lucky life: {self.names[y]} {len(when)} times in its last {len(rows)} pictures")
        if when:
            folder = self.home.parent / m.get("run", self.a.name) / "gifts"  # back to the learner whose life it was: several may have the same coach
            folder.mkdir(exist_ok=True)
            key = y + NAMES * 64 * m["star"]  # what it is called on its way, the first time it is passed
            torch.save(dict(when=m["when"] | {key: min(when)}, pads=np.asarray(m["pads"]), **{k: m[k] for k in ("star", "save", "seed", "idle", "late", "born")}), folder / "new.tmp")
            os.replace(folder / "new.tmp", folder / f"{time.time_ns()}.pt")

    def means(self):
        """Of every picture the mean of its parts, worked out once; the bank itself stays in half numbers, or it would fill the card"""
        new = self.tokens.card()[len(self.flat):]
        self.flat = torch.cat([self.flat] + [x[:, 5:].float().mean(1) for x in new.split(4096)])
        return self.flat

    def gists(self):
        """Like gist() for the whole bank"""
        return F.normalize(self.means() - self.means().mean(0), dim=-1)

    def name(self, moments):
        pictures = [m["big"] for m in moments] if moments and "big" in moments[0] else [p[0] for p in self.camera.draw(moments)]
        fits = [np.abs(p[::3, ::3].astype(int) - m["rgb"].astype(int)).mean() < 14 for p, m in zip(pictures, moments)]
        moments, pictures = [m for m, f in zip(moments, fits) if f], [p for p, f in zip(pictures, fits) if f]
        cuts = [range(k, min(k + 8, len(moments))) for k in range(0, len(moments), 8)]
        text = NAME.format(brief=self.brief, what=WHAT, names=self.list(), n="{n}")

        def one(cut):
            parts = [text.replace("{n}", str(len(cut)))]
            for k, i in enumerate(cut):
                parts += [f"Picture {k + 1}:", pictures[i]]
            return ask(ROLE, parts, self.a.namer, "low")

        fresh, self.named = 0, []
        folder = self.home / "seen"
        folder.mkdir(exist_ok=True)
        for cut, job in [(c, self.pool.submit(one, c)) for c in cuts]:
            try:
                rows, cost = job.result()
            except Exception as e:
                self.say(f"no answer for {len(cut)} pictures: {e!r:.200}")
                continue
            self.dollars += cost
            self.asked += len(cut)
            for row in rows if isinstance(rows, list) else []:
                k = int(row.get("picture", 0)) - 1
                if not 0 <= k < len(cut) or not row.get("name"):
                    continue
                m, new = moments[cut[k]], str(row["name"]) not in self.names
                y = self.add(row["name"], row.get("looks") or row.get("sees") or "")
                fresh += new
                self.named.append((m, y))
                if m["why"] == "paid":
                    self.right.setdefault(m["name"], []).append((self.round, int(self.beside(self.leads(m["star"]), m["name"], y))))
                self.tokens.append(m["tokens"]), self.label.append(y), self.small.append(m["rgb"]), self.number.append(self.count)
                with open(self.home / "named.jsonl", "a") as f:  # `truth` is written for the examiner; nothing here reads it
                    f.write(json.dumps(dict(round=self.round, why=m["why"], head=self.names[m["name"]] if m["name"] >= 0 else None, 
                                            name=self.names[y], sees=row.get("sees"), at=m["at"], age=len(m["pads"]), truth=m["truth"])) + "\n")
                torch.save(dict(rgb=pictures[cut[k]], name=self.names[y]), folder / f"{self.count:05d}.pt")
                self.count += 1
        return fresh

    # ---------------------------------------------------------------- the sense
    def fit(self):
        y, bank = torch.tensor(self.label, device=self.dev), self.tokens.card()
        known = torch.nonzero(y >= 0).flatten()
        x, y = lambda rows: bank[known[rows]].float(), y[known]
        n, k = len(y), len(self.names)
        every = torch.arange(n, device=self.dev)
        look = lambda head, rows: torch.cat([head(x(part)) for part in rows.split(2048)])
        many = torch.bincount(y, minlength=k).float()
        weight = torch.where(many > 0, (many.clamp(min=1)) ** -0.5, 0.0)
        weight = weight / (weight * many).sum() * n
        test = torch.rand(n, device=self.dev, generator=torch.Generator(self.dev).manual_seed(0)) < 0.15

        def train(on, steps, seed=0, head=None, rate=1e-3):
            torch.manual_seed(self.round * 10 + seed)
            head = (copy.deepcopy(head) if head else Head(k).to(self.dev)).train()
            opt = torch.optim.AdamW(head.parameters(), rate, weight_decay=0.05)
            rows = every[on]
            for s in range(steps):
                b = rows[torch.randint(len(rows), (256,), device=self.dev)]
                for g in opt.param_groups:
                    g["lr"] = rate * min(1, s / 20, (steps - s) / steps * 2)
                loss = F.cross_entropy(head(x(b), 0.3), y[b], weight, label_smoothing=0.05)
                opt.zero_grad()
                loss.backward()
                opt.step()
            return head.eval()

        report = {}
        if test.sum() > 10 and (self.round % 10 == 0 or not self.mixed):
            head = train(~test, 1200)
            with torch.no_grad():
                guess = look(head, every[test]).argmax(-1)
            report["unseen_right"] = round(float((guess == y[test]).float().mean()), 3)
            seen, wrong = Counter(y[test].tolist()), Counter(zip(y[test].tolist(), guess.tolist()))
            self.mixed = [f"- {self.names[a]}: taken for {self.names[b]} in {100 * m / seen[a]:.0f} of 100 pictures" for m, a, b in sorted(((m, a, b) for (a, b), m in wrong.items()), key=lambda x: -x[0] / (seen[x[1]] + 4))
                          if a != b and a and m >= 2 and m / seen[a] > 0.12 and self.looks[a]][:40]
        # the last head goes on learning beside two new ones; released is the one that forgot the fewest places of the way: one forgotten costs
        # every life begun meanwhile
        places, tries = [c for c in {i for r in self.routes for i in r.way} if many[c] >= 4], []
        heads = [train(every, 600, 1), train(every, 600, 2)]
        if self.head is not None:
            heads.append(train(every, 400, 0, self.head if self.head.whole.out_features == k else grown(self.head, k), 5e-4))
        for head in heads:
            with torch.no_grad():
                sure, name = look(head, every).softmax(-1).max(-1)
            right = ((sure > 0.8) & (name == y)).float()
            good = [float(right[y == c].mean()) for c in places] or [1.0]
            tries.append((np.mean(good) - sum(r < 0.3 for r in good), sum(r < 0.3 for r in good), len(tries), head))
        score, forgot, which, self.head = max(tries, key=lambda t: t[:3])
        report |= dict(known=round(float(score + forgot), 2), forgotten=forgot, head=["new", "new", "last"][which])
        head = self.head
        middle = self.means()[known].mean(0)
        g = F.normalize(self.means()[known] - middle, dim=-1)
        near = torch.full((k,), 2.0, device=self.dev)
        for c in range(k):
            own = g[y == c]
            if len(own) >= 3:
                alike = own @ own.T - 3 * torch.eye(len(own), device=self.dev)
                near[c] = max(0.4, float(alike.max(1).values.quantile(0.05)) - 0.03)
        torch.save(dict(names=self.names, middle=middle, bank=g, of=y, near=near, want=(many > 0) & (many < 16), head=head.state_dict()), self.home / "sense.tmp")
        os.replace(self.home / "sense.tmp", self.home / "sense.pt")
        return report

    def leads(self, star):
        """The places of a way, the bridge first if it is a second way"""
        route = self.routes[star % OVER]
        return route.bridge * (star >= OVER) + route.way

    def beside(self, way, a, b):
        """The same place, or the next one on the way: whoever is paid a step too early or too late still goes the right way"""
        at = {i: [k for k, y in enumerate(way) if y == i] for i in (a, b)}
        return a == b or any(abs(j - k) == 1 for j in at[a] for k in at[b])

    def lately(self, i):
        """Was the head right in the moments it paid for situation i? The last dozen of the last eight rounds; older ones judged another head."""
        return [r for k, r in self.right.get(i, []) if k > self.round - 8][-12:]

    def publish(self):
        """The learner pays only for situations that the head has seen often enough, has not lately mistaken, and sees in most of those who pass them."""
        many = Counter(self.label)
        try:
            seen = json.loads((self.home / "seen.json").read_text())
            well = {int(i) for r, told in zip(self.routes, seen) if r.saved and told["whole"] >= 8 for i, share in told["seen"].items() if share >= 0.5}
            for k, (r, told) in enumerate(zip(self.routes, seen)):
                if told["whole"] >= 8:  # a new name needs pictures before anybody can say that the eye does not see it
                    blind = {i for i in r.way[:-1] if many[i] >= 2 * FEW and told["seen"].get(str(i), 0) < (0.5 if i in r.blind else 0.34)}
                    # what the eye sees well on ways that really led to their goal is missing here because it did not happen: this end was reached without the goal
                    if new := blind & well - set(r.proof) if not r.saved else set():
                        r.proof += new
                        self.say(f"way {k}: {told['whole']} lives came to its end without {', '.join(self.names[i] for i in new)}; from now on nobody is paid behind it who has not seen it")
                    blind -= well
                    if blind != r.blind and not r.done:
                        self.say(f"way {k}: the eye hardly ever sees {', '.join(self.names[i] for i in blind - r.blind) or 'nothing new'}; now it does see {', '.join(self.names[i] for i in r.blind - blind) or 'nothing new'}")
                    r.blind = blind
        except (OSError, ValueError):
            pass
        rows = []
        for r in self.routes:
            trusted = lambda i: many[i] >= 4 and (len(x := self.lately(i)) < 5 or np.mean(x) >= (0.5 if i in r.steps + r.bridge else 0.75))  # what is paid already stays unless it is mostly wrong
            must = r.must + r.proof
            way = r.way[:next((k for k, i in enumerate(r.way) if i in must and not trusted(i)), None)]  # nothing is paid behind what must come first and is not known yet
            steps = r.steps if r.done else [i for i in way if trusted(i) and i not in r.blind]  # what is learned stays as it is
            steps = [i for k, i in enumerate(steps) if k == 0 or i != steps[k - 1]]
            rows.append(dict(goal=r.choice, steps=steps, over=[i for i in r.lost if trusted(i) and "game_over" in self.names[i]], names=[self.names[i] for i in steps],
                             whole=r.done or bool(way and way == r.way and trusted(way[-1])), must=[] if r.done else must, save=r.save, after=r.after, number=r.number,
                             bridge=[i for i in r.bridge if trusted(i)]))
            r.steps = steps
        text = json.dumps(dict(stars=rows), indent=1)
        path = self.home / "ladder.json"
        (self.home / "names.json").write_text(json.dumps(self.names))
        wish = {i: w for r in reversed(self.routes) for i, w in r.wish.items()}  # where two ways share a place the older one says it
        (self.home / "wishes.json").write_text(json.dumps([wish.get(i, "") for i in range(len(self.names))]))
        if not path.exists() or path.read_text() != text:
            (self.home / "ladder.tmp").write_text(text)
            os.replace(self.home / "ladder.tmp", path)
            for k, row in enumerate(rows):
                if not self.routes[k].done:
                    self.say(f"way {k}, paid now: {' > '.join(row['names'])}{' (whole)' if row['whole'] else ''}")

    # ---------------------------------------------------------------- the rounds
    def say(self, text):
        line = f"{time.strftime('%H:%M:%S')} {text}"
        print(line, flush=True)
        with open(self.home / "coach.log", "a") as f:
            f.write(line + "\n")

    def grow(self):
        """Somebody has come to the end of a way and left the game's own save behind: the ways to the next goals begin with it. Whether it holds what it should
        is read off the counter in the picture. When most tries come to the end the way is learned."""
        for route in self.routes:
            rows, _ = self.lives(route, 6, "won")
            if route.saved and not route.done and sum(n for n, _ in rows) > 150 and sum(n * x for n, x in rows) / sum(n for n, _ in rows) > 0.6:
                route.done = True
                self.say(f"way {self.routes.index(route)} is learned")
        for path in sorted((self.home / "saves/new").glob("*.bin")):
            route = self.routes[int(path.name.split("_")[0])]
            if not route.saved:
                x = dict(seed=1, idle=5, late=0, pads=np.zeros(30, np.uint32), save=path.relative_to(self.home))
                answer, cost = ask(ROLE, [COUNTER.format(brief=self.brief, ask=self.game.counter), self.camera.draw([x])[0][0]], self.a.namer, "low")
                self.dollars += cost
                self.say(f"way {self.routes.index(route)} has come to its end; the counter of its save shows {answer}")
                if answer.get("number") == route.number + 1:
                    save = f"saves/{route.number + 1}_{self.routes.index(route)}.bin"
                    os.replace(path, self.home / save)
                    route.saved = True
                    for r in self.routes:  # the others begin with the newest save too: one goal after the other
                        if not r.saved:
                            r.save, r.after, r.number = save, self.routes.index(route), route.number + 1
                    continue
            path.unlink()
        last = max((r for r in self.routes if r.saved), key=lambda r: r.number, default=None)
        while last and self.a.next and sum(not r.saved for r in self.routes) < self.a.branches and all(r.way for r in self.routes):
            save = f"saves/{last.number + 1}_{self.routes.index(last)}.bin"
            self.routes.append(Route(self.a.next.format(number=last.number + 1), save, self.routes.index(last), last.number + 1))

    def run(self):
        spool = self.home / "spool"
        while not (self.home / "STOP_COACH").exists():
            start, moments = time.time(), []
            for path in sorted(spool.glob("*.pt"))[-24:]:
                moments += torch.load(path, weights_only=False)
            for path in spool.glob("*.pt"):
                path.unlink()
            picked = self.choose(moments) if moments else []
            want = [y for r in self.routes if not r.done for y in self.unseen(r)]
            fresh = self.name(picked) if picked else 0
            for m, y in [next((m, z) for m, z in self.named if z == y and "when" in m) for y in want if any(z == y and "when" in m for m, z in self.named)]:
                self.echo(m, y)
            self.round += 1
            self.grow()
            for route in self.routes:
                if route.planning and route.planning.done():
                    try:
                        split = self.take(route, route.planning.result())
                        if split:
                            self.anew(split)
                    except Exception as e:
                        self.say(f"no way: {e!r:.300}")
                    route.planning = None
                if route.building and route.building.done():
                    try:
                        self.stand(route, route.building.result())
                    except Exception as e:
                        self.say(f"no bridge: {e!r:.300}")
                    route.building = None
                if route.after >= 0 and not route.building and time.time() - route.built > 3 * self.a.rest:
                    share, many = self.found(route)
                    if many >= 40 and share < 0.25:
                        route.building, route.built = self.build(route, share), time.time()
                if self.mixed and not route.planning and not route.done and not any(r.planning for r in self.routes):  # one after the other: each must know the others
                    stuck, grows, ago = self.stuck(route), self.grows(route), time.time() - route.asked
                    if not route.way or ago > self.a.rest and (stuck or not grows):
                        route.planning, route.asked = self.plan(route, stuck), time.time()
            if len(self.label) >= 8:
                report = self.fit()
                self.publish()
                self.keep()
                torch.cuda.empty_cache()  # the bank grows a little every time and never fits into the room it had before
                right = {self.names[k]: f"{sum(v)}/{len(v)}" for k in self.right if (v := self.lately(k))}
                self.say(f"round {self.round}: {len(moments)} came, {len(picked)} looked at, {fresh} new names, {len(self.label)} pictures named, "
                         f"{sum(map(bool, self.looks))} names, {report}, paid right {right}, ${self.dollars:.2f}, {time.time() - start:.0f} s")
            time.sleep(max(1, self.a.every - (time.time() - start)))
        self.camera.close(), self.lens.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--game", default="sm64")
    p.add_argument("--goal", required=True)
    p.add_argument("--namer", default="claude-sonnet-5-6")
    p.add_argument("--thinker", default="claude-opus-5-6")
    p.add_argument("--card", type=int, default=2)
    p.add_argument("--every", type=float, default=15)
    p.add_argument("--fresh", type=int, default=24)
    p.add_argument("--patience", type=float, default=150)
    p.add_argument("--rest", type=float, default=200, help="seconds that a way is practised before it may change")
    p.add_argument("--next", default="", help="the goal after each goal; {number} stands for how many he has")
    p.add_argument("--branches", type=int, default=2, help="so many next goals are practised side by side")
    first = int(os.environ.get("FIRST", 0))  # the first processor of the learner whose helper this is
    p.add_argument("--cpus", type=int, nargs="*", default=[c + t for c in range(first + 3, first + 11) for t in (0, 64)])
    Coach(p.parse_args()).run()
