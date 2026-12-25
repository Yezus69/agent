"""The world of this problem: real games, played live. It knows the truth; the agent sits in another process, behind a fence, and gets pictures and the booklet.
python world.py PLAN.json     (judge.py writes the plan)"""
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

BEAT, H, W, PADS = 0.1, 480, 640, 18


class Seat:
    """The agent. It is asked once for every picture; the games do not wait longer than a beat for what it says."""

    def __init__(self, plan, n):
        self.see = np.memmap(plan["live"] + "/pictures", np.uint8, "w+", shape=(n, H, W, 3))
        self.say = np.memmap(plan["own"] + "/pads", np.float32, "w+", shape=(n, PADS))
        self.log, self.tell = plan["log"], []
        self.p = subprocess.Popen(plan["seat"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(plan["log"], "w"), env=plan["env"], cwd=plan["own"], start_new_session=True)
        json.dump(self.p.pid, open(plan["live"] + "/seat", "w"))

    def wait(self, limit, for_):
        import select

        came = select.select([self.p.stdout], [], [], limit)[0]
        if not came or not self.p.stdout.read(1):
            tail = [l for l in open(self.log, errors="replace").read().splitlines() if l.strip() and "Loading weights" not in l][-14:]
            print(json.dumps(dict(broke=f"the agent {'crashed' if came else 'took too long (' + str(round(limit)) + ' s)'} while {for_}", tail=[l[:300] for l in tail])), flush=True)
            os._exit(1)

    def ask(self, alive, late):
        t = time.perf_counter()
        self.p.stdin.write((json.dumps(dict(alive=alive, late=late, news=self.tell)) + "\n").encode()), self.p.stdin.flush()
        self.tell = []
        self.wait(40, "playing")
        return np.nan_to_num(np.array(self.say)).clip(-1, 1), time.perf_counter() - t


def sheet(path, reel, title):
    """What it saw and what it pressed, a dozen moments of one life"""
    import cv2

    keep = [reel[int(i)] for i in np.linspace(0, len(reel) - 1, min(12, len(reel)))]
    out = np.zeros((3 * 200 + 24, 4 * 240, 3), np.uint8)
    for k, (t, im, pad, near) in enumerate(keep):
        im = cv2.resize(im[..., ::-1], (240, 180), interpolation=cv2.INTER_AREA)
        y, x = 24 + k // 4 * 200, k % 4 * 240
        out[y : y + 180, x : x + 240] = im
        cv2.arrowedLine(out, (x + 14, y + 190), (int(x + 14 + 9 * pad[0]), int(y + 190 - 9 * pad[1])), (255, 255, 255), 1)
        cv2.putText(out, f"{t / 10:.0f}s " + " ".join(b for b, v in zip(BUTTONS, pad[4:]) if v > 0.5) + f"  goal {near:.0f}", (x + 28, y + 194), 0, 0.38, (255, 255, 255), 1)
    cv2.putText(out, title[:150], (4, 16), 0, 0.42, (0, 255, 255), 1)
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 80])


def jumps(a, b):
    """How often the stick points another way (by more than a radian) than a tenth of a second before"""
    long, turned = np.minimum(np.hypot(*a.T), np.hypot(*b.T)) > 0.3, np.abs(np.angle(np.exp(1j * (np.arctan2(*b.T) - np.arctan2(*a.T))))) > 1
    return float((long & turned).sum() / max(1, long.sum()))


class Mario:
    """Super Mario 64 from the start of the game, some bodies at once. What it is worth is read from the game's memory, afterwards, by the examiner only."""

    def __init__(self, plan, hands):
        sys.path.insert(0, plan["couch"])
        from yard.cold import Sm64

        self.n, self.ticks, self.t, self.hands = plan["mario"], plan["mario_ticks"], 0, hands
        self.game, self.book = Sm64(self.n, Path(plan["live"]) / "sims", plan["seed"] % 1000 + 1, plan["card"]), Sm64.book
        self.rgb, self.reel, self.job = self.game.first(), [], None

    def show(self):
        return self.rgb.repeat(2, 1).repeat(2, 2)

    def go(self, pads):
        self.pads = np.array(pads)
        if self.t % 300 == 0:
            self.reel.append((self.t, self.rgb.copy(), self.pads.copy()))
        self.job = self.hands.submit(self.game.press, self.pads)

    def come(self):
        self.rgb = self.job.result()
        self.game.note(self.t, self.pads)
        self.t += 1

    def told(self):
        """How far each body came; the bridge and the castle count only before it first died, for who dies outside is put back on the bridge"""
        out, R = [], np.stack(self.game.rows, 1)
        for x, r in zip(self.game.told(), R):
            free = ~np.isin(r[:, 5].astype(np.int64), (0x20001305, 0x20001306, 0x1308, 0x130A, 0x20001300, 0x1302))[1:]
            still = (np.hypot(np.diff(r[:, 2]), np.diff(r[:, 4])) < 1.5) & (np.hypot(r[1:, 8], r[1:, 9]) > 0.5) & free
            before = lambda k: x[k] is not None and x[k] < (x["first_death"] or 1e9)
            push = r[:, 8:10]
            out.append(dict(jumps=jumps(push[:-1], push[1:]), bridge=before("bridge"), castle=before("castle"), level=x["world"] is not None, stars=x["stars"], deaths=x["deaths"], blind=float(still.sum() / max(1, free.sum())), at={k: x[k] for k in ("bridge", "castle", "world", "star")}))
        return out


BUTTONS = ["a", "b", "x", "y", "l", "r", "zl", "zr", "start", "select", "up", "down", "left", "right"]


def main(plan):
    sys.path.insert(0, plan["code"])
    import torch

    torch.set_num_threads(2)
    from yard import crowd
    from yard.crowd import Body
    from yard.stage import Gone

    crowd.Stage = partial(crowd.Stage, twin=False)  # nobody looks ahead here; a game without its twin cannot drift apart from it either

    n, r, t0 = plan["n"], np.random.default_rng(plan["seed"]), time.time()
    todo = {}
    for q in plan["questions"]:
        todo.setdefault(q["game"], []).append(q)
    games, hands, got, none, late, beats, ready = list(todo), ThreadPoolExecutor(8), [], [], [], 0, 0
    seat = Seat(plan, n + plan["mario"])  # it learns while the games are being loaded
    lots = plan.get("on")  # a brain made of parts: which of them are on in which life
    with_ = lambda book, life: book | dict(on=lots.get(life, [])) if lots is not None else book
    bodies = list(hands.map(lambda i: Body(i, games[i % len(games)], plan["card"], plan["live"] + "/games.log", Path(plan["home"])), range(n)))
    looks, m = Path(plan["looks"]), plan["mario"]
    looks.mkdir(parents=True, exist_ok=True)
    mario = Mario(plan, hands) if m else None  # its bodies come after the others: n, n + 1, ..

    def next_(b):
        """The next spot for this body: of its own game as long as there is one, for another game takes ten seconds to load"""
        if not todo.get(b.name):
            left = max(todo, key=lambda g: len(todo[g]), default=None)
            if left is None or not todo[left] or len(todo[left]) < 2 and ready and time.time() - ready > 120:
                b.state = "resting"
                return
            b.name, b.state = left, "moving"
            b.moving = hands.submit(b.fresh, left)
            return
        b.q = todo[b.name].pop(0)
        before = np.fromfile(b.q["pads"], np.float32).reshape(-1, PADS)[: b.q["at"]] if b.q["at"] else ()
        b.alone = False
        b.start(b.q["seed"], b.q["hard"], 0.0, 0.0, False, False, before)

    def over(b, how):
        q = b.q
        if how == "apart" and not (q.get("again") and plan["whole"]):  # the drawn game and its twin no longer show the same, so that nobody knows how far it came: no test. Once more, then never mind
            print("no test:", b.name, q["k"], "after", b.t, flush=True)
            if q.get("again"):
                none.append((b.name, q["k"]))
            else:
                todo[b.name].append(q | dict(again=True))
        else:
            count(b, how)
        if how == "over":
            return
        try:
            next_(b)
        except Gone:
            b.name, b.state, b.moving = b.name, "moving", hands.submit(b.fresh, b.name)

    def count(b, how):
        q, o = b.q, b.o
        got.append(dict(on=lots.get(f"{b.name}:{q['k']}", []) if lots is not None else None, part=b.part, body=b.i, game=b.name, why=q["why"], at=q["at"], k=q["k"], ended=how, first=b.first, ticks=b.t, blind=b.blind, jumps=jumps(np.array(b.pushed[:-1]).reshape(-1, 2), np.array(b.pushed[1:]).reshape(-1, 2)), progress=float(o["progress"]), began=b.began, deaths=b.deaths, closest=round(float(b.closest), 1), there=b.there, wants=b.wants, did=b.did, won=int(o["ended"]) == 2))
        if b.first is None or plan["whole"] or lots is not None and len(b.reel) > 1:  # where parts are tested, also what was made: the first time is worth looking at
            where = f"MADE after {b.first / 10:.0f} s" if b.first is not None else "never came near" if b.closest > 3 else f"was there {b.there / 10:.0f} s"
            sheet(looks / f"{b.name}_{q['k']}.jpg", b.reel, f"{b.name}: to do here: {q['why'] or 'come forward'} (button {b.wants}); {where}, nearest {b.closest:.1f} body heights, {'a part of it done, ' if b.part else ''}died {b.deaths} times")

    [next_(b) for b in bodies]
    seat.wait(plan["seconds"] + 240, "waking up or learning")
    if os.path.exists(plan["own"] + "/kept.pt"):  # what it has learned before the games began may be kept for others; what it saw in them may not
        shutil.copyfile(plan["own"] + "/kept.pt", plan["live"] + "/kept.pt")
    ready = time.time()
    if mario:
        seat.tell += [dict(i=n + i, book=with_(mario.book, f"mario:{i}")) for i in range(m)]
        press = np.zeros((m, PADS), np.float32)
    while any(b.state != "resting" for b in bodies) or mario and mario.t < mario.ticks:
        if time.time() - ready > plan["longest"]:
            [over(b, "over") for b in bodies if b.state == "living"]
            break
        for b in bodies:
            try:
                if b.state == "moving" and b.moving.done():
                    b.moving.result(), next_(b)
                if b.state == "loading" and b.stage.begun():
                    b.begin(r, 0.0)
                    b.closest, b.there, b.wants, b.did, b.reel, b.began, b.blind, b.pushed, b.part = np.inf, 0, "-", 0, [], float(b.o["progress"]), 0, [], 0
                    seat.tell.append(dict(i=b.i, book=with_(b.book, f"{b.name}:{b.q['k']}")))
                elif b.state == "loading" and time.time() - b.since > 120:
                    raise Gone("does not begin")
            except Gone as e:
                print("a game broke:", b.name, e, flush=True)
                b.state, b.moving = "moving", hands.submit(b.fresh, b.name)
        B, M = [b for b in bodies if b.state == "living"], mario and mario.t < mario.ticks
        if not B and not M:
            time.sleep(0.02)
            continue
        for b in bodies:
            seat.see[b.i] = b.stage.frame[..., :3] if b.state == "living" else 0
        if mario:
            seat.see[n:] = mario.show() if M else 0
        if plan["black"]:
            seat.see[:] = 0

        def go():
            if M and mario.t < mario.ticks:
                mario.go(press)
            for b in B:
                b.path.append(b.guise.to_game(b.pend))
                b.stage.press(b.path[-1], aside=True)

        def come():
            if M and mario.job:
                mario.come()
                mario.job = None
            for b in list(B):
                try:
                    b.stage._wait(90)
                    b.o = b.stage.now()
                except Gone as e:
                    print("a game broke:", b.name, e, flush=True)
                    B.remove(b)
                    b.state, b.moving = "moving", hands.submit(b.fresh, b.name)
                    continue
                b.t += 1
                was, t, o = b.seen_at if b.t > 1 else b.o["truth"][32:35].copy(), b.o["truth"], b.o
                b.seen_at = t[32:35].copy()
                b.blind += int(np.hypot(*b.pend[:2]) > 0.5 and np.linalg.norm((t[32:35] - was)[[0, 2]]) < 0.012 * max(0.1, t[40]) and not t[42])
                b.pushed.append(b.pend[:2].copy())
                b.deaths += int(o["died"])
                off = float(np.linalg.norm(t[50:53] - t[32:35]) / max(0.1, t[40])) if t[48] > 0 and not t[42] else np.inf
                b.closest = min(b.closest, off)
                if off < 3:
                    b.there += 1
                    if t[58] >= 0:
                        b.wants, b.did = BUTTONS[int(t[58]) - 4] if t[58] >= 4 else "-", b.did + int(b.pend[int(t[58])] > 0.5)
                if b.t % (10 if not plan["whole"] else 50) == 1:
                    b.reel.append((b.t, b.stage.frame[::4, ::4, :3].copy(), np.array(b.pend), min(off, 999)))
                if b.first is None and o["progress"] > b.began + 1e-3:
                    b.first = b.t
                elif o["gain"] > 0:  # a part of the way to the next step forward, for which the game gives nothing yet
                    b.part += 1
                if o["progress"] > b.far + 1e-3:
                    b.far, b.came = float(o["progress"]), b.t
                stop = "through" if b.first is not None and not plan["whole"] else ["", "lost", "won"][int(o["ended"])] or ("apart" if not o["same"] else "time" if b.t >= plan["limit"] or plan["whole"] and b.t - b.came > plan["patience"] else "")
                if stop:
                    B.remove(b), over(b, stop)

        go()
        pads, spent = seat.ask([b.i for b in B] + ([n + i for i in range(m)] if M else []), late[-1] if late else 0)
        come()
        missed = int(spent / BEAT)
        late.append(missed)
        for _ in range(missed):  # it thought too long: meanwhile the thumbs stay where they are
            if B or M:
                go(), come()
        beats += 1
        if plan["real"]:
            time.sleep(max(0.0, BEAT - spent))
        for b in B:
            b.pend = pads[b.i].copy()
        if mario:
            press = pads[n:].copy()
    if mario:
        import cv2

        for i in range(m):
            rows = [np.concatenate([cv2.resize(im[i][..., ::-1], (240, 180), interpolation=cv2.INTER_AREA) for _, im, _ in mario.reel[a : a + 4]], 1) for a in range(0, len(mario.reel) // 4 * 4, 4)]
            if rows:
                cv2.imwrite(str(looks / f"mario_{i}_every_30_s.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 82])
    json.dump(dict(got=got, none=none, mario=[x | dict(on=lots.get(f"mario:{i}", []) if lots is not None else None) for i, x in enumerate(mario.told())] if mario else [], beats=beats, late=float(np.mean(np.array(late) > 0)) if late else 0, slow=float(np.mean(late)) if late else 0, ready=round(ready - t0), whole=round(time.time() - t0)), open(plan["out"], "w"))
    os._exit(0)


if __name__ == "__main__":
    main(json.load(open(sys.argv[1])))
