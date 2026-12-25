"""A body steered by a mind: it plays and is graded. The mind goes by its name (yard/mind.py); none: the body alone; truth: a perfect mind (practice games only) that knows the goal and the next step and says them through the same pipe, --late seconds after the picture.
python -m yard.steer brain.pt out/ --in sm64 --mind sonnet --bodies 4 --minutes 3
python -m yard.steer brain.pt out/ --in school --games drowned_keys,errand_town --lives 3 --minutes 1.5 --mind sonnet
Every mind meets the same layouts. What it was shown and what it said is under out/<body>/: talk.jsonl, the pictures, film.mp4. The truth is read by the examiner only."""
import argparse
import base64
import hashlib
import json
import math
import os
import random
import time
import zlib
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch

from yard import crowd
from yard.learn import EYES
from yard.mind import MINDS, SIDES, Mind
from yard.player import NB, Brain, Player
from yard.reader import Signs, beside
from yard.sheet import Around, Sheet
from yard.sight import SINH, uv_of
from yard.stage import PAD, RUNS, Stage, metres
from yard.words import booklet

THERE = 1.0  # body heights: so near it is at the place
CODE = hashlib.sha1(b"".join(f.read_bytes() for f in sorted(Path(__file__).parent.glob("*.py")))).hexdigest()[:10]  # only runs of the same code may be compared
sights = lambda truth, depth: crowd.in_sight(truth, metres(depth, truth[29], truth[30]))


def feel(P):
    """What the bodies feel at this moment, as numbers: the way gone and the places they are to go to, in the life's frame; those places from the feet, and on the picture; the senses"""
    tilt, at = P.eyes.own["tilt"][:, None].expand(-1, 2, -1).float(), P.heeds[:, :2, :3] + SINH(P.eyes.own["feet"])[:, None]
    uv = uv_of(at, tilt)
    front = (at[..., 1] * tilt[..., 0].cos() + at[..., 2] * tilt[..., 0].sin() > 0.1) & ((uv - 0.5).abs() < 0.5).all(-1)
    return {k: v.float().cpu().numpy() for k, v in dict(way=P.memo["way"], yaw=P.memo["yaw"], wanted=P.wanted, wants=P.wants, heeds=P.heeds, felt=P.out["felt"].float().sigmoid(), uv=uv, front=front, dark=P.dark).items()}


class Truth(Mind):
    """A perfect mind: it knows the way to the goal and points as far along it as can be seen, or says the direction, as late as a real one"""

    def __init__(self, name, late, legs):
        super().__init__(name, late)
        self.legs, self.presses = legs, not os.environ.get("YARD_WHERE")  # YARD_WHERE=1: it says where to go and never what to press

    def start(self):
        self.ready.set()

    def show(self, sheet, t, report, truth, depth):
        if t < self.due or truth[48] <= 0:
            return
        if truth[64] < 1:
            raise SystemExit("the games in this --home do not say the way (truth[64] is 0), only the next step: take studio/school_dev")
        sees, told, late = sights(truth, depth), crowd.place_told(truth, (1, 1)), max(1, round(10 * self.who[1]))
        place = lambda k: ("at", sheet.place(None, (sees[k] % 20 + 0.5) / 20, (sees[k] // 20 + 0.5) / 15)) if sees[k] >= 0 else ("way", math.atan2(told[k, 0], told[k, 1]), float(np.hypot(*told[k, :2])))
        self.due = t + late
        way = crowd.ahead(truth, [(truth, metres(depth, truth[29], truth[30]))], self.legs)
        self.answers.append(dict(go=[("at", sheet.place(None, *q[1:])) if len(q) == 3 else ("way", *q) for q in way], end=place(0), press=(PAD[int(truth[58])], True) if truth[58] >= 4 and self.presses else None, fine=True, t=t, sheet=sheet, took=late / 10, due=self.due, asked=report, jpg=None))


class Beside:
    """Somebody sits beside one body for one life: pictures and feelings go out, orders come in, and all of it is written down."""

    def __init__(self, a, P, i, signs, put, folder, film, life=0):
        self.a, self.P, self.i, self.signs, self.put, self.folder, self.life = a, P, i, signs, put, folder, life
        self.mind = Truth("truth", a.late, a.legs) if a.mind == "truth" else Mind(a.mind, a.think) if a.mind != "none" else None
        folder.mkdir(parents=True, exist_ok=True)
        self.log, self.film = open(folder / "talk.jsonl", "w"), cv2.VideoWriter(str(folder / "film.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480)) if film else None
        self.page = self.said = self.coming = self.order = self.arrived = self.spot = None  # what the screen says; what the mind said, as a page, and one still on its way; since when it has a spot to go to and how far that was; when it got there; where it feels the spot to be
        self.line, self.after, self.before, self.around = "", "", "", Around()
        self.rows = []  # every tick: when, where it was to go (4 places as the body feels them), which orders held, what was pressed, the way gone by its own feeling, the truth: where it is, how tall, the next step
        self.past, self.took, self.n = deque(maxlen=41), [], Counter()  # (tick, way, pad) of the last seconds; seconds for each answer; what is counted
        self.legs = []  # the places to go to after the one it is now going to
        self.obeyed = self.heard = self.silent = 0  # when the last answer became an order; when the last one that could be read did; the longest time between two of these
        self.lost = None  # since when all is new, because it went dark
        self.sums = np.zeros(4)  # by its own feeling: body heights gone under an order, and how many of them toward the spot; ticks with an order and a known truth, and in how many of them the spot lay the right way

    def words(self, page=None):
        """The screen says something new, or the mind does: the body reads both"""
        self.page = page or self.page
        if (both := beside(self.page, self.said)) is not None:
            self.put(self.i, both)

    def obey(self, t):
        """Before the body looks: the answers that count by now become orders"""
        P, i = self.P, self.i
        if self.coming and self.coming.done():
            self.said, self.coming = self.coming.result(), None
            self.words()
        for a in self.mind.got(t) if self.mind else ():
            self.took.append(a["took"])
            taken = {}
            for k, q in ((1, a.get("go", "same")), (0, a.get("end", "same"))):
                if q != "same":
                    places = self.places([("way", 0.0, 0.0)] if q == "stay" else q if isinstance(q, list) else [q] if q else [], a["sheet"])  # stay: the place is where it stood when the mind saw it
                    taken[k] = P.lead(i, k, places[0] if places else None, a["sheet"].t) or not q
                    if k == 1:
                        self.legs = places[1:]
            if 1 in taken and a["go"] == "stay":
                P.near[i, 1] = -1  # one is never done with staying
            if a["fine"]:
                P.quiet[i] = bool(a.get("quiet"))
                self.n["hands off"] += bool(a.get("quiet"))
            if a.get("press"):
                P.order_press(i, PAD.index(a["press"][0]) - 4, a["press"][1])
                self.n["presses asked"] += 1
            self.n.update(answers=1, unreadable=not a["fine"], too_late=sum(not x for x in taken.values()), too_soon=a["t"] < self.obeyed)  # too soon: asked with a report that did not know of the answer before
            self.obeyed = t
            if a["fine"]:
                self.silent, self.heard = max(self.silent, t - self.heard), t
            if 1 in taken:
                if self.order and not self.order["stay"]:
                    self.before = f" The one before it went from {self.order['far']:.0f} to {self.order['now']:.0f} away in {(t - self.order['t']) / 10:.0f} s."
                self.order, self.arrived = dict(t=t, far=0.0, now=0.0, stay=a["go"] == "stay") if taken[1] and a["go"] else None, None
                self.lost = None if taken[1] else self.lost
            if a.get("say") and a["say"] != self.line:
                self.line, self.coming = a["say"], self.signs.tell(a["say"])
            self.after = a.get("after") or self.after
            if a["jpg"]:
                (self.folder / f"{a['t']:04d}.jpg").write_bytes(base64.b64decode(a["jpg"]))
            self.log.write(json.dumps({k: v for k, v in a.items() if k not in ("jpg", "sheet")} | dict(counts_from=t, taken=taken, spot_until_now=self.spot)) + "\n"), self.log.flush()

    def places(self, spots, sheet):
        """Spots of a sheet, or directions, one after the other -> where they lie in the frame of the life. A direction goes on from the spot before it. What the body does not remember ends the way"""
        out = []
        for kind, *q in spots:
            of, *at = sheet.find(*q[0]) if kind == "at" else (None,)
            self.n["looked back"] += of is not None
            to = self.P.place_of(self.i, at, sheet.tick(of)) if at else self.P.place_off(self.i, *q, sheet.t, out[-1] if out else None)
            if to is None:
                break
            out.append(to)
        return out

    def report(self, t, f):
        """What the body tells the mind: only what it feels itself"""
        o, (x, y), ago = self.order, f["heeds"][self.i, 1, :2], lambda t0: f"{(t - t0) / 10:.0f} s ago"
        if o and o["stay"]:
            out = f"You told me to stay; I am {o['now']:.0f} body heights from there."
        elif o:
            out = f"Your spot is {o['now']:.0f} body heights away, {SIDES[round(math.atan2(x, y) / (math.pi / 4)) % 8]}." + (f" It was {o['far']:.0f} away {ago(o['t'])}." if t > o["t"] + 5 else " I have only just heard of it.") + self.before + (f" After it come {len(self.legs)} more." if self.legs else "")
        else:
            out = f"I think I got to your spot {ago(self.arrived)}." if self.arrived is not None else "I have no spot to go to." if self.lost is None else f"It went dark {ago(self.lost)}. I may be somewhere else now, and your spots hold no more."
        ways, pads = np.array([w[:2] for _, w, _ in self.past]), np.array([p[4:] for *_, p in self.past]) > 0.5
        if len(ways) > 1:
            out += f" In the last {(self.past[-1][0] - self.past[0][0]) / 10:.0f} s I went {np.linalg.norm(np.diff(ways, axis=0), axis=1).sum():.0f} body heights and am {np.linalg.norm(ways[-1] - ways[0]):.0f} from where I was."
            out += " Pressed: " + (", ".join(f"{PAD[4 + j].upper()} {n}x" for j, n in enumerate((pads[1:] & ~pads[:-1]).sum(0)) if n) or "no button") + "."
        gained, hurt, died, well, _ = f["felt"][self.i]
        out += (" I feel I died." if died > 0.5 else " I feel I was hurt." if hurt > 0.5 else " I feel I got something." if gained > 0.5 else "") + f" I feel {100 * well:.0f}% well."
        return "The child: " + out + (" On the screen I read: " + " | ".join(self.page["lines"][:12]) if self.page and self.page["lines"] else "")

    def seen(self, rgb, t, do, f, *truth):
        """After the body has looked and pressed: the mind gets the same picture. truth: for the examiner, and for the perfect mind"""
        i, way, spot, do = self.i, f["way"][self.i], f["heeds"][self.i, 1, :3], np.array(do)
        x, y, up = f["wanted"][i, 1] - way
        far = math.hypot(x, y)
        if self.past and self.order and not self.order["stay"]:
            go, to = way[:2] - self.past[-1][1][:2], f["wanted"][i, 1, :2] - self.past[-1][1][:2]
            self.sums[:2] += np.linalg.norm(go), go @ to / max(1e-3, np.linalg.norm(to))
            if truth and truth[0][48] > 0 and not truth[0][57]:
                r = crowd.place_told(truth[0], (1, 1))[1, :2]
                self.sums[2:] += 1, r @ spot[:2] > 0.7 * np.linalg.norm(r) * np.linalg.norm(spot[:2])
        self.past.append((t, way.copy(), do))
        self.rows.append(np.concatenate([[t], f["heeds"][i].ravel(), f["wants"][i], do, way, truth[0][[32, 33, 34, 40, 53, 54, 55, 48, 42]] if truth else np.zeros(9), crowd.place_told(truth[0], (1, 1))[1] if truth else np.zeros(4)]))
        if f["dark"][i] >= 3:  # the player lets go of all orders then: behind a door, a painting, a fall nothing is where it was
            self.order, self.arrived, self.before, self.lost, self.legs = None, None, "", t, []
        elif self.order:
            self.spot = spot.round(1).tolist()
            self.order.update(far=self.order["far"] or far, now=far)
            if not self.order["stay"] and (not f["wants"][i, 1] or far < THERE and abs(up) < 2):  # done: else it would circle round the place until the mind says something new
                self.P.lead(i, 1, self.legs[0] if self.legs else None)
                self.order = dict(t=t, far=0.0, now=0.0, stay=False) if self.legs else None
                self.arrived, self.before, self.legs = None if self.legs else t, " The one before it I think I reached.", self.legs[1:]
                self.n["arrived"] += 1
        if self.mind:
            eye = rgb.copy() if self.a.sharp else cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)  # what the body gets, however sharp the game draws
            sheet = self.around.sheet(self.P.t, eye, way, f["yaw"][i])
            self.around.keep(self.P.t, eye, way, f["yaw"][i])
            self.mind.show(Sheet(self.P.t, eye * 0) if self.a.shut else sheet, t, self.report(t, f), *(truth if self.a.mind == "truth" else ()))
        if self.film:
            self.a.writer.submit(self.draw, rgb.copy(), do, {k: f[k][i].copy() for k in ("uv", "front", "heeds", "wants")}, f"{t / 10:.0f} s [{self.a.mind} {self.took[-1] if self.took else 0:.1f} s] {self.line}", self.after, sights(*truth) if truth else ())

    def draw(self, rgb, do, f, line, after, sees):
        im = cv2.resize(rgb[..., ::-1], (640, 480), interpolation=cv2.INTER_CUBIC)
        for k, c in ((0, (0, 80, 255)), (1, (255, 200, 0))):  # red: what it is after in the end; blue: where to next. An arrow when that is out of the picture
            if f["wants"][k] > 0 and f["front"][k]:
                at = int(f["uv"][k, 0] * 640), int(f["uv"][k, 1] * 480)
                cv2.circle(im, at, 14, c, 3), cv2.drawMarker(im, at, c, cv2.MARKER_CROSS, 14, 2)
            elif f["wants"][k] > 0:
                w = math.atan2(f["heeds"][k, 0], f["heeds"][k, 1])
                cv2.arrowedLine(im, (320, 300), (int(320 + 90 * math.sin(w)), int(300 - 90 * math.cos(w))), c, 4, tipLength=0.3)
        for k, at in enumerate(sees):  # green, for whoever looks at the film: where the goal (big) and the next step really are
            if at >= 0:
                cv2.circle(im, (at % 20 * 32 + 16, at // 20 * 32 + 16), 7 - 4 * k, (0, 255, 0), 2)
        cv2.circle(im, (590, 400), 34, (255, 255, 255), 2), cv2.circle(im, (int(590 + 30 * do[0]), int(400 - 30 * do[1])), 9, (0, 200, 255), -1)
        cv2.putText(im, " ".join(PAD[4 + j].upper() for j in np.where(do[4:] > 0.5)[0]), (440, 410), 0, 0.9, (0, 200, 255), 3)
        cv2.rectangle(im, (0, 446), (640, 480), (0, 0, 0), -1)
        cv2.putText(im, line, (6, 460), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA), cv2.putText(im, f"after: {after}", (6, 476), 0, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
        self.film.write(im)

    def finish(self, row):
        """The examiner's numbers and those of the talk"""
        if self.a.mind in MINDS:
            self.mind.close(), self.mind.join(20)
        self.log.close()
        np.save(self.folder / "rows.npy", np.array(self.rows, np.float32))
        if self.film:
            self.a.writer.submit(self.film.release)
        s = self.sums
        row.update(took=[round(float(np.quantile(self.took, q)), 2) for q in (0.5, 0.9)] if self.took else None, heeded=round(float(s[1] / max(1, s[0])), 3), pointed_right=round(float(s[3] / max(1, s[2])), 3), **{k: int(self.n[k]) for k in ("presses asked", "answers", "unreadable", "too_late", "too_soon", "arrived", "looked back", "hands off")}, silent=max(self.silent, int(self.rows[-1][0]) - self.heard) / 10 if self.mind and self.rows else 0.0, spent={k: round(v, 3) for k, v in self.mind.spent.items()} if self.mind else {})
        (self.folder / "row.json").write_text(json.dumps({k: v for k, v in row.items() if k != "trace"}, default=float))
        return row


def awake(side, mind):
    """Waits until the mind is up. If it does not come up the body begins alone, and the mind goes on trying (Mind._fresh)"""
    if mind in MINDS and not side.mind.ready.wait(120):
        print(f"{mind} is not up yet: {side.folder.name} begins alone", flush=True)


def again(b):
    """In the place of crowd.Body.again: a game that broke begins anew with the same layout, so that every mind meets the same ones; if it breaks time and again with another one, its seed tells"""
    b.broke += 1
    b.fresh()
    b.start(b.seed + (1 << 23) * (b.broke % 3 == 0), b.hard, b.share, b.much, *b.kind)


def talks(D):
    """How the talks went in these lives: a mind that fell silent must not look like one that had nothing to say. silent: the longest time without a word, in seconds"""
    spent = sum((Counter(d["spent"]) for d in D), Counter())
    return dict({k: sum(d[k] for d in D) for k in ("answers", "unreadable", "too_late", "too_soon", "arrived", "presses asked")}, silent=max(d["silent"] for d in D), did_not_come_up=spent["did not come up"], dollars=round(spent["dollars"], 2))


@torch.inference_mode()
def school(a):
    """The practice games, tick by tick in lock step, but never quicker than the clock while a mind thinks"""
    crowd.Stage, crowd.Body.again = partial(Stage, twin=False), again  # nobody looks ahead here: half the memory
    games, beat, got, side, clock, sat = a.games.split(","), 0.1 * (a.mind in MINDS), [], {}, [], Counter()
    lives = [(g, a.seed + zlib.crc32(g.encode()) % 900 * 1000 + k, a.hard) for k in range(a.lives) for g in games]  # as in yard/score.py
    if a.sights:  # practice: whole games of all kinds in turn, easy and hard ones, and what the body saw wherever its mind led it is written down for that mind to learn from (yard/home.py)
        lives = [(g, s, 0.7 * random.random() ** 2) for g, s, _ in lives]
    c = crowd.Crowd(games, min(a.bodies, len(lives)), f"cuda:{a.card}", a.eyes, card=a.card, share=0.0, log=str(a.out / "games.log"), learn=False, loose=0.0, fast=True, lives=list(lives), room=a.home, told=tuple(int(x) for x in os.environ.get("YARD_TOLD", "0,0").split(",")), sights=a.sights)  # "1,1": it is told at every moment what it is after and where to next, as in practice, to see what the body can do
    c.load(a.brain)
    c.rove = bool(a.sights)
    P, put = c.player, c.player.signs
    P.signs = lambda i, page: side[i].words(page)  # what the mind says stands beside what the screen says
    while len(got) < len(lives):
        start = time.perf_counter()
        for b in c.bodies:
            b.limit = int(min(a.minutes * 600, b.came + a.patience * 600)) if b.state == "living" else 1
            if b.state == "loading" and (b.i not in side or side[b.i].life <= b.life):  # a new life is being laid out: somebody sits down beside it
                side[b.i] = Beside(a, P, b.i, c.signs, put, a.out / (f"{b.name}_{b.seed}" + "_again" * sat[b.name, b.seed]), len(side) < a.films, b.life + 1)
                sat[b.name, b.seed] += 1
                awake(side[b.i], a.mind)
        live = [(b, side[b.i], b.t, b.o["truth"].copy(), b.o["depth"].copy()) for b in c.bodies if b.state == "living"]
        for b, s, t, *_ in live:
            if s.mind:
                s.mind.book = b.book
            s.obey(t)
        whose = {(b.name, b.seed): side[b.i] for b in c.bodies if b.i in side}
        c.tick()
        f = feel(P) if live else None
        for b, s, t, *truth in live:
            s.seen(c.seen[b.i], t, b.pend if b.state == "living" else np.zeros(4 + NB), f, *truth)
        for d in c.done:
            whose[d["game"], d["seed"]].finish(d)
            got += [d] * (d["end"] != "broke")  # that one is played again
            print(json.dumps({k: v for k, v in d.items() if k not in ("trace", "spent", "points", "share")}, default=float), flush=True)
        c.done = []
        time.sleep(max(0.0, start + beat - time.perf_counter()))
        clock += [time.perf_counter() - start] * bool(live)
    c.close()
    np.savez_compressed(a.out / "trace.npz", **{f"{d['game']}_{d['seed']}": d.pop("trace") for d in got})
    mean = lambda D: dict(lives=len(D), steer=round(sum(d["toward"] * d["ticks"] / 10 for d in D) / max(1, sum(d["walked"] for d in D)), 3), won=sum(d["end"] == "won" for d in D), **{k: round(float(np.mean([d[k] for d in D])), 3) for k in ("toward", "progress", "stood", "hurt", "deaths", "heeded", "pointed_right")}, **talks(D))
    return got, dict({g: mean(D) for g in games if (D := [d for d in got if d["game"] == g])}, all=mean(got), ticks_a_second=round(1 / float(np.mean(clock)), 1))


@torch.inference_mode()
def sm64(a):
    """Super Mario 64, by the clock, as yard/cold.py plays it"""
    from yard.alone import Own
    from yard.cold import Running, Sm64, came

    dev, n = f"cuda:{a.card}", a.bodies
    P, signs = Player(a.eyes, Brain(), n, dev, fast=True), Signs(dev)
    P.take(a.brain)
    own = Own(P, "sm64", Sm64.book, booklet(Sm64.book, signs.read)) if a.keep else None
    side = [Beside(a, P, i, signs, own.read if own else P.signs, a.out / f"body_{i}", i < a.films) for i in range(n)]
    for _ in range(6):  # the first looks are slow: before the game begins
        P.act(np.zeros((n, 240, 320, 3), np.uint8)), P.decide()
    game, dice, r = Sm64(n, a.out / "sims", a.seed % 1000, a.card), torch.Generator(device=dev).manual_seed(a.seed), np.random.default_rng(a.seed)
    for i, s in enumerate(side):
        P.begin(i, *booklet(game.book, signs.read)), awake(s, a.mind)
        if s.mind:
            s.mind.book = game.book
    signs.look(np.zeros((n, 240, 320, 3), np.uint8), range(n)), signs.got()
    run, seen, missed, took, pend = Running(game, n, int(a.minutes * 600)), -1, 0, [], np.zeros((n, 4 + NB), np.float32)
    run.start()
    while (now := run.next(seen)) is not None:
        rgb, t, when = now
        missed, seen = missed + t - seen - 1, t
        [side[i].words(page) for i, page in signs.got(wait=False)]
        if t % 10 == 0:
            signs.look(rgb, range(n))
        [s.obey(t) for s in side]
        P.act(rgb)
        do = P.decide(dice, 0.0).cpu().numpy()
        if t < 20:  # the first two seconds by chance, for everybody
            do = np.where(r.random((n, 1)) < 0.15, np.concatenate([(lambda w: np.stack([np.sin(w), np.cos(w)], 1))(r.uniform(0, 2 * np.pi, n)), np.zeros((n, 2)), (r.random((n, NB)) < 0.15) * P.used.cpu().numpy()], 1), pend).astype(np.float32)
        run.pads = pend = do
        if own:
            own.keep(rgb, t)
        P.pressed(do)
        f = feel(P)
        [s.seen(rgb[i], t, do[i], f) for i, s in enumerate(side)]
        took.append(time.perf_counter() - when)
    run.join()
    if own:
        own.store(a.out / "own.pkl", np.stack(run.pressed))
    got = [s.finish(dict(d, body=i)) for i, (s, d) in enumerate(zip(side, game.told()))]
    game.game.close()
    np.savez_compressed(a.out / "rows.npz", rows=np.stack(game.rows, 1).astype(np.float64))
    return got, dict(came(got), stars=sum(x["stars"] for x in got), steer=round(sum(x["toward"] for x in got) / max(1, sum(x["walked"] for x in got)), 3), walked=round(sum(x["walked"] for x in got) / n), heeded=round(float(np.mean([x["heeded"] for x in got])), 3), pictures_missed=round(missed / max(1, seen + 1), 3), **talks(got), hz=round(len(run.late) / run.lasted, 2), ms=round(1000 * float(np.median(took))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("brain"), p.add_argument("out", type=Path)
    p.add_argument("--in", dest="where", default="school", choices=["school", "sm64"])
    p.add_argument("--home", type=Path, default=RUNS / "studio/school")
    for name, usual, what in (("mind", "none", "none, truth, " + ", ".join(MINDS)), ("think", "low", "off, low, medium, high: how long a real mind thinks before it answers"), ("late", 2.0, "seconds after which the word of --mind truth counts"),
                              ("games", "drowned_keys,errand_town", ""), ("lives", 3, "for each game"), ("patience", 99.0, "minutes: a life in the school ends when nothing has come forward for so long"), ("sights", "", "a folder: this is practice, and what is seen is written down there"), ("hard", 0.2, ""), ("minutes", 1.5, "of each life"), ("bodies", 6, "at once"), ("films", 6, ""), ("card", 2, ""), ("legs", 4, "so many spots of the way --mind truth shows at once"), ("shut", 0, "1: the mind gets black pictures only. What it brings about then comes from the words and from what it knew before"), ("sharp", 1, "0: the mind sees a practice game only as sharp as the body does, 320 x 240, and not as it is drawn, 640 x 480"), ("keep", 0, "1: in Super Mario 64 the body's own play is written down for yard/lived.py"), ("seed", 9_000_000, ""), ("eyes", EYES, "")):
        p.add_argument(f"--{name}", type=type(usual), default=usual, help=what)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2), torch.manual_seed(0), torch.cuda.set_device(a.card)  # or it also opens card 0, which may have no room left for that
    a.writer = ThreadPoolExecutor(1)
    lives, all_ = dict(school=school, sm64=sm64)[a.where](a)
    a.writer.shutdown()
    (a.out / f"{a.where}.json").write_text(json.dumps(dict(code=CODE, home=str(a.home), mind=a.mind, think=a.think, late=a.late, brain=a.brain, minutes=a.minutes, all=all_, lives=lives), indent=1, default=float))
    print(json.dumps(all_, default=float))
