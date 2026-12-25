"""A brain from the practice games, dropped cold into a real game: pictures in, gamepad out, by the clock, with nothing but the booklet.
python -m yard.cold brain.pt out/ --bodies 24 --minutes 4 [--blind | --empty | --by forward | --by chance]
The game's memory is read by the examiner only: to say afterwards how far each body came. The first two seconds are pressed by chance, for everybody."""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from yard.learn import EYES
from yard.player import NB, Brain, Player
from yard.reader import Signs
from yard.words import booklet


class Sm64:
    """The adapter: pictures and a gamepad. The booklet is taken from the one in the box (couch/configs/sm64.yaml)."""

    book = dict(title="Super Mario 64", manual="You are Mario, the small man in a red cap and blue overalls. Bowser has stolen the castle's Power Stars and hidden them in worlds inside its paintings and walls. Collect the stars. The game starts on the grounds outside the castle. Doors open when Mario walks into them; a door with a star and a number opens only when you hold that many stars. Jump into a painting on a castle wall to enter its world. Find the star there and touch it. Coins give strength back. Foes, fire and deep falls hurt. Signs and people are read with B, A goes on.",
                buttons=dict(a="jump, hold to jump higher; go on in a talk or menu", b="punch, kick in the air, pick up and throw, read a sign", zl="crouch; in the air pound the ground; while running, with a jump, long jump"))

    def __init__(self, n, folder, seed, card):
        from couch.adapter.fleet import ShardedFleet
        from couch.adapter.sm64_unified import SM64_ACTION_BUTTONS, cont_to_stick_cells

        self.cells, self.names = cont_to_stick_cells, SM64_ACTION_BUTTONS
        self.game = ShardedFleet(n, folder, seed, max(1, n // 4), gpus=(card,), prefix=(15, 25), buttons=SM64_ACTION_BUTTONS)
        self.turned, self.been = np.zeros(n, bool), [dict(rooms=[], stars=0) for _ in range(n)]
        self.rows = []  # for the examiner: room, place, what he does, health, stars and the stick at every tenth of a second

    def first(self):
        return self.game.initial_frames().copy()

    def press(self, pads):
        act = np.zeros((len(pads), 1 + len(self.names)), np.int64)
        act[:, 0] = self.cells(pads[:, :2].astype(np.float32))
        put = lambda name, on: act.__setitem__((slice(None), 1 + self.names.index(name)), on)
        put("A", pads[:, 4] > 0.5), put("B", pads[:, 5] > 0.5), put("Z", pads[:, 10] > 0.5)
        turn = ((np.abs(pads[:, 2]) > 0.4) | (pads[:, 3] < -0.4)) & ~self.turned  # these buttons turn the view one step at every press
        put("C_LEFT", turn & (pads[:, 2] > 0.4)), put("C_RIGHT", turn & (pads[:, 2] < -0.4)), put("C_DOWN", turn & (pads[:, 3] < -0.4))
        self.turned = turn
        return self.game.step(act).copy()

    def note(self, t, pads):
        T = self.game.telem()
        self.rows.append(np.stack([*(T[k].astype(np.float64) for k in ("level", "area", "x", "y", "z", "action", "health", "stars")), pads[:, 0], pads[:, 1]], 1))
        for b, x in zip(self.been, T):
            room = int(x["level"]), int(x["area"])
            if not b["rooms"] or b["rooms"][-1][0] != room:
                b["rooms"].append((room, t))
            b["stars"] = max(b["stars"], int(x["stars"]))

    def told(self):
        """How far each came, and when: the bridge, the end of the talk there, the castle, the first world behind a painting, the first star. steer: as in yard/score.py, toward the next of these places"""
        out, R = [], np.stack(self.rows, 1)
        for b, r in zip(self.been, R):
            level, area, x, y, z, act, health, stars, *_ = r.T
            talk, bridge = np.isin(act.astype(np.int64), (0x20001305, 0x20001306, 0x1308, 0x130A)), (level == 16) & (np.abs(x) < 545) & (y > 800) & (z > -2000) & (z < -177)
            first = lambda m: float(m.argmax()) / 10 if m.any() else None
            on = first(bridge)
            free = None if on is None else first((np.arange(len(r)) / 10 > on + 2) & ~talk)
            told = dict(bridge=on, talked=free, castle=first(level == 6), world=first(~np.isin(level, (6, 16, 26))), star=first(stars > stars[0]), stood=float(talk.sum()) / 10, stars=b["stars"], way=[(list(q), t) for q, t in b["rooms"]][:40])
            dead = (health < 0x100) & (act != 0)  # behind a painting both are nought for two seconds, until the world is there
            for k in np.flatnonzero(np.diff(level * 10 + area)):  # while a room is laid out the numbers say nothing
                dead[max(0, k - 3) : k + 6] = False
            died = np.flatnonzero(np.diff(dead[5:].astype(int)) > 0) + 6
            told.update(deaths=len(died), first_death=float(died[0]) / 10 if len(died) else None)
            goal = np.where((level == 16)[:, None], np.where((z < -170)[:, None], (0, -3155), (0, -177)), np.where((np.hypot(x + 3122, z + 793) < 480)[:, None], (-5222, -154), (-3122, -793)))
            here, go = np.stack([x, z], 1), np.stack([np.diff(x), np.diff(z)], 1)
            to, flat = goal[:-1] - here[:-1], np.hypot(*go.T)
            far = np.hypot(*to.T)
            ok = (np.diff(level) == 0) & np.isin(level[:-1], (6, 16)) & (area[:-1] == 1) & ((act[:-1].astype(np.int64) & 0x1000) == 0) & (flat < 330) & (far > 94)
            told.update(toward=float(((go * to).sum(1) / far.clip(1))[ok].sum()) / 94, walked=float(flat[ok].sum()) / 94)  # 94 units to a metre
            out.append(told)
        return out


def came(told):
    """How many bodies came so far, the middle time in seconds, and how many of them before they ever died: who dies outside the castle is put back on the bridge, so to die is a way to get there"""
    at = lambda k: [x[k] for x in told if x[k] is not None]
    return {k: [len(at(k)), round(float(np.median(at(k) or [0]))), sum(x[k] is not None and x[k] < (x["first_death"] or 1e9) for x in told)] for k in ("bridge", "talked", "castle", "world", "star")}


class Running(threading.Thread):
    """The game goes on by the clock, whoever plays it: every tenth of a second it takes what is on the gamepad then, and shows its next picture. It waits for nobody."""

    def __init__(self, game, n, ticks):
        super().__init__(daemon=True)
        self.game, self.ticks, self.pads, self.late, self.lasted = game, ticks, np.zeros((n, 4 + NB), np.float32), [], 1.0
        self.pressed = []  # what was on the gamepad from every picture to the next
        self.now, self.new = (game.first(), 0, time.perf_counter()), threading.Condition()

    def run(self):
        clock = begin = time.perf_counter()
        for t in range(self.ticks):
            clock += 0.1
            time.sleep(max(0.0, clock - time.perf_counter()))
            self.late.append(time.perf_counter() - clock)
            clock = max(clock, time.perf_counter() - 0.1)
            pads = self.pads
            self.pressed.append(pads)
            rgb = self.game.press(pads)
            self.game.note(t, pads)
            with self.new:
                self.now = rgb, t + 1, time.perf_counter()
                self.new.notify()
        self.lasted = time.perf_counter() - begin
        with self.new:
            self.now = None
            self.new.notify()

    def next(self, seen):
        """The newest picture, its number and when it was there; waits while there is none newer than `seen`; None when the game is over"""
        with self.new:
            while self.now is not None and self.now[1] <= seen:
                self.new.wait(1.0)
            return self.now


def draw(films, rgb, do):
    for i, f in enumerate(films):
        im = cv2.resize(rgb[i][..., ::-1], (640, 480), interpolation=cv2.INTER_CUBIC)
        cv2.circle(im, (560, 420), 34, (255, 255, 255), 2), cv2.circle(im, (int(560 + 30 * do[i, 0]), int(420 - 30 * do[i, 1])), 9, (0, 200, 255), -1)
        cv2.putText(im, " ".join(b for b, on in zip(("A", "B", "Z"), (do[i, 4] > 0.5, do[i, 5] > 0.5, do[i, 10] > 0.5)) if on), (420, 435), 0, 1.0, (0, 200, 255), 3)
        f.write(im)


@torch.inference_mode()
def main(a):
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    dev, n = f"cuda:{a.card}", a.bodies
    P = Player(a.eyes, Brain(), n, dev, fast=True)
    if not a.empty:
        P.take(a.brain)
    for _ in range(6):  # the first looks are slow: before the game begins
        P.act(np.zeros((n, 240, 320, 3), np.uint8))
        P.decide()
    game, dice, r = Sm64(n, a.out / "sims", a.seed, a.card), torch.Generator(device=dev).manual_seed(a.seed), np.random.default_rng(a.seed)
    signs = Signs(dev)
    [P.begin(i, *booklet(game.book, signs.read)) for i in range(n)]
    signs.look(np.zeros((n, 240, 320, 3), np.uint8), range(n)), signs.got()
    films = [cv2.VideoWriter(str(a.out / f"film_{i}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480)) for i in range(min(n, a.films))]
    writer, pend, took, seen, missed = ThreadPoolExecutor(1), np.zeros((n, 4 + NB), np.float32), [], -1, 0
    run = Running(game, n, int(a.minutes * 600))
    run.start()
    while (now := run.next(seen)) is not None:
        rgb, t, when = now
        missed, seen = missed + t - seen - 1, t
        if not a.blind:  # words on the screen are read aside, once a second
            [P.signs(i, page) for i, page in signs.got(wait=False)]
            if t % 10 == 0:
                signs.look(rgb, range(n))
        P.act(np.zeros_like(rgb) if a.blind else rgb)
        do = P.decide(dice, a.loose).cpu().numpy()
        if a.by == "chance" or t < 20:  # no brain at all: ways and buttons by chance, kept up for a while
            do = np.where(r.random((n, 1)) < 0.15, np.concatenate([(lambda w: np.stack([np.sin(w), np.cos(w)], 1))(r.uniform(0, 2 * np.pi, n)), np.zeros((n, 2)), (r.random((n, NB)) < 0.15) * P.used.cpu().numpy()], 1), pend).astype(np.float32)
        elif a.by == "forward":  # runs on and jumps, without looking
            do = np.tile(np.array([0, 1, 0, 0, t % 6 < 3] + [0] * (NB - 1), np.float32), (n, 1))
        run.pads = pend = do
        took.append(time.perf_counter() - when)
        P.pressed(do)
        writer.submit(draw, films, rgb, do)
    run.join(), writer.shutdown()
    told = game.told()
    [f.release() for f in films]
    game.game.close()
    np.savez_compressed(a.out / "rows.npz", rows=np.stack(game.rows, 1).astype(np.float64))
    all_ = dict(brain=str(a.brain), by=a.by, blind=a.blind, empty=a.empty, loose=a.loose, bodies=n, minutes=a.minutes, **came(told), stars=sum(x["stars"] for x in told), steer=round(sum(x["toward"] for x in told) / max(1, sum(x["walked"] for x in told)), 3), stood=round(float(np.mean([x["stood"] for x in told]))), deaths=sum(x["deaths"] for x in told), ms=[round(1000 * float(np.quantile(took, q))) for q in (0.5, 0.95, 0.99)], pictures_missed=round(missed / max(1, seen + 1), 3), game_late=round(float(np.mean(np.array(run.late) > 0.02)), 3), hz=round(len(run.late) / run.lasted, 2))
    json.dump(dict(all_, lives=told), open(a.out / "told.json", "w"))
    print(json.dumps(all_))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("brain", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--bodies", type=int, default=8)
    p.add_argument("--minutes", type=float, default=5)
    p.add_argument("--loose", type=float, default=0.0)
    p.add_argument("--blind", action="store_true", help="a black picture")
    p.add_argument("--empty", action="store_true", help="weights that learned nothing")
    p.add_argument("--by", default="pupil", choices=["pupil", "forward", "chance"], help="who plays")
    p.add_argument("--films", type=int, default=2)
    p.add_argument("--card", type=int, default=0)
    p.add_argument("--seed", type=int, default=77)
    p.add_argument("--eyes", default=EYES)
    main(p.parse_args())
