"""A team of agents on one hard problem that a machine can mark.

The team works in rounds. In a round everybody starts with a clean head: the locked goal, one page of what is known, the marks so far. Each
first tries to break the best claim of another house, then builds something better. The judge, not an agent, says what is better. Between
rounds a strong mind that has done none of the work reads the raw record and writes the page anew. Nobody carries a long memory along, so
nobody drifts; what is known lives on the page and in the record."""
import ast
import hashlib
import json
import os
import random
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import minds

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = 450  # words on the page of what is known; more is not read
PAGE_MINUTES = 9
NOTE = 120  # words of a finding


def bones(path):
    """What a file does, without its comments and its layout: two files with the same bones are one try."""
    try:
        tree = ast.parse(open(path, errors="replace").read())
    except (SyntaxError, ValueError):
        return path
    for n in ast.walk(tree):
        if isinstance(getattr(n, "body", None), list) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str):
            n.body = n.body[1:] or [ast.Pass()]
    return hashlib.md5(ast.dump(tree).encode()).hexdigest()


class Team:
    def __init__(self, folder, problem, groups, rounds, minutes, seconds, cards, floor=15.0):
        """groups: {name: dict(houses=[...], angle=text, alone=bool, share=part of the card time)}. floor: percent of each plan's week that is never touched."""
        self.folder, self.problem, self.groups, self.rounds, self.minutes, self.seconds, self.cards, self.floor = folder, problem, groups, rounds, minutes, seconds, cards, floor
        sys.path.insert(0, f"{HERE}/problems/{problem}")
        import judge

        self.judge = judge
        self.public, self.private = folder + "/public", folder + "/private"
        for d in (self.public, self.private, folder + "/inbox", folder + "/rooms", folder + "/logs"):
            os.makedirs(d, exist_ok=True)
        os.chmod(self.private, 0o700)
        self.brief = open(f"{HERE}/problems/{problem}/BRIEF.md").read()
        if "\nIN PLAY: " not in self.brief.split("\n## ")[0]:
            raise SystemExit("BRIEF.md does not say what the player will do better with this and which test in real play decides it: a line beginning with IN PLAY: before the GOAL: line. Without it no team starts.")
        self.goal = self.brief.split("\n## ")[0].strip()
        self.lock, self.tries, self.notes, self.waiting, self.running = threading.Lock(), [], [], [], {}
        self.round, self.ends, self.over, self.tasks, self.says, self.crowds = 0, 0.0, False, {}, {}, {}
        if os.path.exists(folder + "/record.jsonl"):
            for line in open(folder + "/record.jsonl"):
                r = json.loads(line)
                self.keep(r)
                if r["kind"] == "event" and r["text"].endswith(" over"):
                    self.round = r["round"]  # a team that was stopped goes on after its last whole round

    # ---- the record

    def write(self, **row):
        row = dict(at=time.strftime("%H:%M:%S"), round=self.round) | row
        with self.lock:
            with open(self.folder + "/record.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            self.keep(dict(row))
        return row

    def keep(self, row):
        """A try that was picked for its mark and run again from other seeds is worth the mean of the later runs: the mark it was picked for was mostly luck."""
        if row["kind"] == "again" and row["score"] is not None:
            t = next(t for t in self.tries if t["id"] == row["id"])
            t.setdefault("later", []).append(row["score"])
            t["score"] = float(np.mean(t["later"]))
        elif row["kind"] in ("try", "note"):
            (self.tries if row["kind"] == "try" else self.notes).append(row)

    def sees(self, group):
        """What a group may know: in the first round, and for ever if it works alone, only its own work."""
        own = [t for t in self.tries if t["group"] == group]
        if self.round < 2 or self.groups[group].get("alone"):
            return own, [n for n in self.notes if n["group"] == group], []
        mine_too = [t for t in self.tries if not self.groups[t["group"]].get("alone")]
        return own, [n for n in self.notes if not self.groups[n["group"]].get("alone")], mine_too

    def board(self, group):
        own, notes, all_ = self.sees(group)
        good = sorted((t for t in all_ or own if t.get("score") is not None), key=lambda t: t["score"])
        line = lambda t: f"#{t['id']:<3} {t['score']:.4f}{' (mean of ' + str(len(t['later'])) + ' more runs)' if t.get('later') else ' (one run)'}  {t['house']:6} {t['group']:9} {'(' + format(t['adds'], '+.4f') + ' to the joint answer when it came) ' if t.get('adds') else ''}{'[' + t['short'] + '] ' if t.get('short') else ''}{t['idea']}"
        left = max(0, self.ends - time.time()) / 60
        out = [self.goal.splitlines()[-1], f"Round {self.round} of {self.rounds}, {left:.0f} minutes left in it. {len(self.waiting) + len(self.running)} runs wait or run for all.", ""]
        if hasattr(self.judge, "together") and len(good) > 1:
            with self.lock:
                crowd, mark = self.joint([t["id"] for t in good])
            if crowd:
                out += [f"JOINT ANSWER, the mean of what {' '.join('#' + str(i) for i in crowd)} say: {mark:.4f} (chosen on all games but one, marked on that one, each in turn). This is what counts in the end: a try that errs in another way than these and lowers it is worth more than one that is better alone and says the same."]
        out += [f"BEST SINGLE TRIES (lower is better; differences under {self.judge.NOISE:g} are noise)"] + [line(t) for t in good[:8]]
        out += ["", "YOUR GROUP'S LAST TRIES"] + [line(t) if t.get("score") is not None else f"#{t['id']:<3} broke   {t['house']:6} {t['idea']}: {t['why'][:160]}" for t in own[-8:]]
        now = [t for t in list(self.running.values()) + self.waiting if t["group"] == group or all_ and not self.groups[t["group"]].get("alone")]
        out += ["", "UNDER WAY (do not do the same)"] + [f"#{t['id']:<3} {t['house']:6} {t['group']:9} {t['idea']}" for t in now[:12]]
        out += ["", "FINDINGS"] + [f"[{n['house']}, {n['group']}] {n['text']}" for n in notes[-8:]]
        return "\n".join(out)

    # ---- what the tries know together

    def joined(self, crowd):
        """The marks of the averaged answers of these tries, game by game; kept, for the same crowds come up again and again."""
        key = frozenset(crowd)
        if key not in self.crowds:
            self.crowds[key] = np.array(self.judge.together([self.says[i] for i in crowd])["each"])
        return self.crowds[key]

    def gather(self, pool, but=None, most=5):
        """Tries that err in different ways are better averaged than any one of them. Taken one after the other, each time the one that helps most, without a look at the game `but`. -> [numbers]"""
        for i in pool:
            if i not in self.says:
                path = f"{self.private}/tries/{i:04d}/says.npy"
                self.says[i] = np.load(path) if os.path.exists(path) else None
        pool, crowd, mark = [i for i in pool if self.says[i] is not None], [], np.inf
        while len(crowd) < min(most, len(pool)):
            new = min((float(np.mean(np.delete(self.joined(crowd + [i]), [] if but is None else but))), i) for i in pool if i not in crowd)
            if new[0] > mark - 0.0003:
                break
            crowd, mark = crowd + [new[1]], new[0]
        return crowd

    def joint(self, pool):
        """What the best joint answer of these tries is worth: chosen on all games but one and marked on that one, each game in turn."""
        first = self.gather(pool)
        return first, float(np.mean([self.joined(self.gather(pool, g))[g] for g in range(len(self.joined(first)))])) if first else np.inf

    def adds(self, group, new):
        """-> (the best joint answer of the tries this group may know, its mark, how much the new one brings it forward; below 0 it sets it back)"""
        own, _, all_ = self.sees(group)
        pool = [t["id"] for t in (all_ or own) if t.get("score") is not None and t["id"] != new]
        before, (crowd, after) = self.joint(pool)[1], self.joint(pool + [new])
        return crowd, after, before - after if np.isfinite(before) else 0.0

    # ---- the judge's queue

    def pump(self):
        """Take what the rooms hand in, run it where a card is free, hand the marks back. First comes the side, team or lone agents, that has had the least of its share this round, and in it the group:
        so both sides get the same card time, and what lies between them at the end is what sharing brought."""
        alone = lambda g: bool(self.groups[g].get("alone"))
        part = lambda g: self.groups[g].get("share", 1)
        whole = lambda side: sum(part(g) for g in self.groups if alone(g) == side)
        fits = getattr(self.judge, "fits", lambda solution, card: True)
        with ThreadPoolExecutor(len(self.cards)) as hands:
            free = list(self.cards)
            while not self.over:
                for name in sorted(os.listdir(self.folder + "/inbox")):
                    if name.endswith(".json"):
                        try:
                            self.receive(name)
                        except Exception as e:  # one slip nobody can read must not stop the judge
                            self.write(kind="event", text=f"slip {name} could not be read: {e!r}")
                while free and self.waiting:
                    now = [x["group"] for x in self.tries if x["round"] == self.round] + [x["group"] for x in list(self.running.values())]
                    due = sorted(self.waiting, key=lambda t: ((sum(alone(g) == alone(t["group"]) for g in now) + 1) / whole(alone(t["group"])), (now.count(t["group"]) + 1) / part(t["group"]), t["id"]))
                    t, card = next(((t, c) for t in due for c in free if fits(t["home"] + "/solution.py", c)), (None, None))
                    if t is None:  # what waits needs a card that is still busy
                        break
                    self.waiting.remove(t), free.remove(card)
                    self.running[t["id"]] = t
                    hands.submit(self.run, t, card).add_done_callback(lambda _, c=card: free.append(c))
                time.sleep(0.5)

    def receive(self, name):
        path = f"{self.folder}/inbox/{name}"
        os.rename(path, path + ".seen")
        ask = json.load(open(path + ".seen"))
        group, house, room = ask["group"], ask["house"], f"{self.folder}/rooms/{ask['room']}"
        if ask["kind"] == "board":
            return self.reply(ask, self.board(group))
        if ask["kind"] == "note":
            self.write(kind="note", group=group, house=house, text=" ".join(str(ask["text"]).split()[:NOTE]))
            return self.reply(ask, "noted")
        code = os.path.realpath(os.path.join(room, ask["file"]))  # a link out of the room is not a file in the room
        if not code.startswith(os.path.realpath(room) + "/") or not os.path.isfile(code):
            return self.reply(ask, f"there is no {ask['file']} in your folder")
        made = bones(code)
        for t in self.tries + self.waiting + list(self.running.values()):  # a lone agent is not told what the team has tried, nor the team what a lone one has
            if t.get("made") == made and (t["group"] == group or not self.groups[group].get("alone") and not self.groups[t["group"]].get("alone")):
                self.write(kind="same", group=group, house=house, id=t["id"], idea=" ".join(str(ask["idea"]).split()[:40]))
                return self.reply(ask, f"no card was spent: this is the same program as try #{t['id']} of {t['house']} in {t['group']}, " + (f"which has {t['score']:.4f} ({len(t.get('later', [])) or 1} runs)" if t.get("score") is not None else "which broke" if "score" in t else "which is waiting or running now") + ". Do something nobody has done.")
        with self.lock:
            number = 1 + max([t["id"] for t in self.tries + self.waiting] + list(self.running), default=0)
            home = f"{self.private}/tries/{number:04d}"
            os.makedirs(home)
            shutil.copyfile(code, home + "/solution.py")
            self.waiting.append(dict(kind="try", id=number, group=group, house=house, idea=" ".join(str(ask["idea"]).split()[:40]), against=ask.get("against"), ask=ask, home=home, room=ask["room"], made=made))
        os.makedirs(self.public + "/tries", exist_ok=True)

    def run(self, t, card):
        try:
            self.mark(t, card)
        finally:
            self.running.pop(t["id"], None)

    def mark(self, t, card):
        try:
            r = self.judge.judge(t["home"] + "/solution.py", "open", self.seconds, card, seed=t["id"] % 100)  # seeds above 100 mean: run anew
        except Exception as e:
            r = dict(score=None, lines=[repr(e)[:300]])
        if r.get("off") is not None:
            np.save(t["home"] + "/off.npy", r["off"])
        best = min((x["score"] for x in self.sees(t["group"])[2] or self.sees(t["group"])[0] if x.get("score") is not None), default=None)
        row = {k: t[k] for k in ("kind", "id", "group", "house", "idea", "against", "room", "made")} | {k: r[k] for k in ("score", "share", "right", "took", "short") if r.get(k) is not None} | dict(why="" if r["score"] is not None else " / ".join(r["lines"])[:700])
        row["score"] = r["score"]
        words = "\n".join(r["lines"])
        if r.get("says") is not None and r["score"] is not None:
            np.save(t["home"] + "/says.npy", r["says"])
            with self.lock:
                crowd, mark, adds = self.adds(t["group"], t["id"])
            row["adds"] = round(adds, 5)
            words += f"\njoint answer of the tries you know, the mean of {' '.join('#' + str(i) for i in crowd)}: {mark:.4f} on games it was not chosen by; this try " + (f"brings it forward by {adds:.4f}" if adds > 0 else f"sets it back by {-adds:.4f}" if adds < 0 else "changes nothing in it")
        self.write(**row)
        back = [f for f in ("log.txt", "trace.pt") if os.path.exists(f"{t['home']}/{f}")]  # what it printed, and what it wrote down on the way: back to whoever made it
        for f in back:
            os.makedirs(f"{self.folder}/rooms/{t['room']}/{t['id']:04d}", exist_ok=True)
            shutil.copyfile(f"{t['home']}/{f}", f"{self.folder}/rooms/{t['room']}/{t['id']:04d}/{f}")
        words += f"\nin your folder now: {', '.join(format(t['id'], '04d') + '/' + f for f in back)}" if back else ""
        if r["score"] is not None and best is not None:
            words += f"\nbest you know of: {best:.4f}; this one is {'BETTER by' if r['score'] < best else 'worse by'} {abs(best - r['score']):.4f}" + (" (within the noise)" if abs(best - r["score"]) < self.judge.NOISE else "")
        left = (self.ends - time.time()) / 60
        words += f"\n{self.goal.splitlines()[-1]}\n{left:.0f} minutes left in this round." + (" Do not start anything big. Say now what you learned: ./note \"...\"" if left < 4 else "")
        self.reply(t["ask"], f"try #{t['id']}\n{words}")

    def reply(self, ask, text):
        path = f"{self.folder}/rooms/{ask['room']}/in/{ask['ticket']}"
        with open(path + ".part", "w") as f:
            f.write(text)
        os.rename(path + ".part", path)

    # ---- a round

    def words_for(self, group, house, k, room, times=1):
        g, r = self.groups[group], self.round
        own, _, all_ = self.sees(group)
        good = sorted((t for t in (all_ or own) if t.get("score") is not None), key=lambda t: t["score"])
        task = self.tasks.get(f"{group}-{k + 1}")
        rival = self.rival(group, house)
        page = f"\n\n# What is known (written from the record by a mind that did none of the work)\n\n{open(self.public + '/page.md').read()}" if r > 1 and not g.get("alone") and os.path.exists(self.public + "/page.md") else ""
        first = f"""
YOUR TASK in this round, given to nobody else: {task}
The files of the tries it names are in best/. When it is settled, go on from what it showed.""" if task else "" if r == 1 or rival is None else f"""
FIRST, challenge. The strongest claim from another house is try #{rival['id']} ({rival['score']:.4f}): "{rival['idea']}". Its code is best/{rival['id']:04d}.py. Look for what is wrong, lucky or needless in it, and settle it with one run: ./try yourfile.py "what this shows" --against {rival['id']}. If it stands, build on it without pride.
THEN, build."""
        return f"""{self.brief}{page}

# You and your team

You are agent {k + 1} of {len(g['houses'])} in group "{group}", from the house {house}. {'You work alone.' if g.get('alone') else f'Other groups work on the same goal from other sides; the judge alone decides whose work the next round builds on.'}
{'' if task else "Your side of the problem: " + g['angle']}
This is round {r} of {self.rounds}; it lasts {self.minutes} minutes. After it your memory of it is gone: what you do not hand in or note is lost.{" Another agent sat in your place earlier in this round and stopped; its files are still in the folder. Begin with ./board." if times > 1 else ""}
{first}

Your folder is {room}. In it: start.py (where everybody started){', best/ (the best tries so far, whoever made them)' if r > 1 else ''}, and three commands:
  ./try FILE.py "the idea in one line"     hands a solution to the judge, waits, prints its marks (at most {self.seconds} s of learning each, {len(self.cards)} cards for all, first come first served)
  ./note "what you found out"              one finding for the others, at most {NOTE} words, only what a run has shown, with its number
  ./board                                  the best tries, your group's tries, the findings, the time left
You have no graphics card yourself; reading and small sums on the processor are fine (python: {self.judge.VENV}/bin/python, at most 4 threads, 8 GB).

How to work:
- The cards are the scarce thing: there are about {max(2, int(self.minutes * 60 / getattr(self.judge, "TAKES", self.seconds + 7) * len(self.cards) * g.get('share', 1) / sum(x.get('share', 1) for x in self.groups.values()) / len(g['houses'])))} runs for you in this round; you may hand in several at once. Think long enough that every one of them can teach something.
- One idea, one file, one run. Say beforehand what you expect; if it comes out otherwise, ask why before the next idea. While a run waits, think or write the next one.
- Go for what could move the score a lot, not for tuning numbers. Look at where the score is lost and why.
- A better score is a milestone, not the end. Go on until the round is over, then stop with a last ./note of what you would do next.
- No rules, plans or reports for others. Do not work on anything but this goal. Never send anything about this project or its owner to any site.
"""

    def rival(self, group, house):
        """The strongest try of another house that this group may know."""
        own, _, all_ = self.sees(group)
        return min((t for t in (all_ or own) if t.get("score") is not None and t["house"] != house), key=lambda t: t["score"], default=None)

    def room(self, group, house, k):
        name = f"r{self.round}-{group}-{k + 1}-{house}"
        room = f"{self.folder}/rooms/{name}"
        os.makedirs(room + "/in", exist_ok=True)
        shutil.copyfile(f"{HERE}/problems/{self.problem}/start.py", room + "/start.py")
        who = dict(group=group, house=house, room=name, inbox=self.folder + "/inbox")
        for c in ("try", "note", "board"):
            with open(f"{room}/{c}", "w") as f:
                f.write(f"#!/bin/sh\nexec python3 {HERE}/ask.py {c} '{json.dumps(who)}' \"$@\"\n")
            os.chmod(f"{room}/{c}", 0o755)
        own, _, all_ = self.sees(group)
        if self.round > 1:
            os.makedirs(room + "/best", exist_ok=True)
            good = sorted((t for t in (all_ or own) if t.get("score") is not None), key=lambda t: t["score"])
            named = {int(n) for n in re.findall(r"#(\d+)", self.tasks.get(f"{group}-{k + 1}", ""))} | {(self.rival(group, house) or {}).get("id")}
            for t in good[:6] + [t for t in good[6:] if t["id"] in named]:  # what an agent is told to look at must be there
                shutil.copyfile(f"{self.private}/tries/{t['id']:04d}/solution.py", f"{room}/best/{t['id']:04d}.py")
        return name, room

    def play(self):
        """One round: everybody in, everybody out."""
        self.ends = time.time() + self.minutes * 60
        used = minds.meters()
        inside = []
        for group, g in self.groups.items():
            for k, house in enumerate(g["houses"]):
                if used.get("claude" if house == "fable" else house) is not None and used["claude" if house == "fable" else house] > 100 - self.floor:
                    self.write(kind="event", text=f"{house} stays out of round {self.round}: its week is used up to the owner's share")
                    continue
                name, room = self.room(group, house, k)
                inside.append([group, house, k, name, room, None, 0])
        for x in inside:
            x[5] = self.enter(x)
        while time.time() < self.ends and not os.path.exists(self.folder + "/STOP"):
            for x in inside:
                if x[5].poll() is not None and self.ends - time.time() > 240 and x[6] < 4:  # it stopped early: a fresh one goes on in its place
                    self.count(x)
                    x[5] = self.enter(x)
            time.sleep(3)
        for x in inside:
            done = x[5].poll() is not None
            minds.stop(x[5]), self.count(x, cut=not done)
        self.waiting.clear()
        while self.running:
            time.sleep(1)
        halt = os.path.exists(self.folder + "/STOP")
        self.write(kind="event", text=f"round {self.round} {'stopped' if halt else 'over'}", meters=minds.meters(), before=used)

    def enter(self, x):
        group, house, k, name, room, _, times = x
        x[6] = times + 1
        lessons = getattr(self.judge, "DATA", None)
        return minds.start(house, room, self.words_for(group, house, k, room, x[6]), f"{self.folder}/logs/{name}-{x[6]}.jsonl", read=[HERE, *([lessons + "/public"] if lessons else []), *getattr(self.judge, "READ", [])], write=[self.folder + "/inbox"], hide=[])

    def count(self, x, cut=False):
        words, wrote, read, bad = minds.said(x[1], f"{self.folder}/logs/{x[3]}-{x[6]}.jsonl")
        self.write(kind="shift", group=x[0], house=x[1], room=x[3], wrote=wrote, read=read, cut=cut, bad="" if cut else str(bad)[-300:], last=" ".join(str(words).split()[:60]))

    # ---- between rounds

    def digest(self, house="fable"):
        """A mind that did none of the work reads the whole record and the best code, and writes the page the next round starts from."""
        self.write(kind="event", text="the page is being written")
        page = max(PAGE_MINUTES, getattr(self.judge, "PAGE_MINUTES", 0))
        room = f"{self.folder}/rooms/page{self.round}"
        os.makedirs(room + "/tries", exist_ok=True)
        open_ = [t for t in self.tries if not self.groups[t["group"]].get("alone")]
        for t in open_:
            shutil.copyfile(f"{self.private}/tries/{t['id']:04d}/solution.py", f"{room}/tries/{t['id']:04d}.py")
        with open(room + "/record.jsonl", "w") as f:
            for r in open_ + [n for n in self.notes if not self.groups[n["group"]].get("alone")]:
                f.write(json.dumps(r) + "\n")
        shutil.copyfile(f"{HERE}/problems/{self.problem}/start.py", room + "/start.py")
        if os.path.exists(self.public + "/page.md"):
            shutil.copyfile(self.public + "/page.md", room + "/page_before.md")
        rerun = threading.Thread(target=self.race, args=(room + "/again.jsonl",))
        rerun.start()
        seats = "\n".join(f"- {n}-{k + 1} (house {h}; its side so far: {self.tasks.get(f'{n}-{k + 1}') or g['angle']})" for n, g in self.groups.items() if not g.get("alone") for k, h in enumerate(g["houses"]))
        runs = getattr(self.judge, "RACE", 6)
        minutes = (runs + runs // 2) * getattr(self.judge, "TAKES", 2 * self.seconds + 24) / len(self.cards) / 60
        text = f"""{self.brief}

# Your part

A team of agents has just worked a round on this. You did none of the work. In {room} are record.jsonl (every try with its idea and its marks, every note), tries/NNNN.py (the code of each try), start.py{', page_before.md (the page this round started from)' if self.round > 1 else ''}. Read the record whole and the code of the ten best and of the most surprising tries; compare code, not claims. Differences under {self.judge.NOISE:g} are noise. While you read, the best {runs} are run once more from another seed and the better half of them once again; the marks come into again.jsonl, all of them within about {minutes:.0f} minutes. Do not say what is best before they are there. A try is worth the mean of these later runs; the mark it was picked for does not count, it was mostly luck.

Write page.md in {room}, at most {PAGE} words, plain, for agents who start with a clean head and will read nothing else:
1. Where we stand: the best score, which try, and what in its code really makes it better (judge by comparing tries that differ in one thing; say when you cannot tell).
2. What is settled: ideas that helped and ideas that did not, each with try numbers. Correct anything in the earlier page or in a note that the marks do not bear out.
3. What the best tries of different groups have that the others lack, and exactly how to put them together.
4. What nobody has tried that could move the score a lot. Think hard here; this is what you are for.
Then the last part, headed "## Tasks": for each agent one line "name: ..." (name as below, at most 60 words) with what it does first next round, so plain that it can begin at once, and naming the tries it needs (#N). No two the same or nearly so, and nothing that has been run: once four agents, all told to challenge the same try, handed in the very same file. Of all tasks about a third should take a leading try apart to see which part carries it, a third join what different groups found, a third go where nobody has been.
{seats}

No rules, no procedures, no praise. You have {page} minutes in all and are stopped after that: have a first page.md down after half of them, then make it better. Then answer with the one word: written."""
        for house in (house, "claude", "codex"):
            log = f"{self.folder}/logs/page{self.round}-{house}.jsonl"
            p = minds.start(house, room, text, log, read=[HERE])
            try:
                p.wait(page * 60)
            except Exception:
                minds.stop(p)
            _, wrote, read, bad = minds.said(house, log)
            self.write(kind="shift", group="page", house=house, room=f"page{self.round}", wrote=wrote, read=read, bad=str(bad)[:300], last="")
            if os.path.exists(room + "/page.md"):
                break
        rerun.join()
        if not os.path.exists(room + "/page.md"):
            return
        shutil.copyfile(room + "/page.md", f"{self.public}/page{self.round}.md")

    def turn(self):
        """Take the last page to heart: what is known for everybody, a new task for each agent."""
        if not os.path.exists(f"{self.public}/page{self.round}.md"):
            return
        body, _, tasks = open(f"{self.public}/page{self.round}.md").read().partition("## Tasks")
        with open(self.public + "/page.md", "w") as f:
            f.write(body.strip() + "\n")
        seats = {f"{n}-{k + 1}" for n, g in self.groups.items() if not g.get("alone") for k in range(len(g["houses"]))}
        self.tasks = {}
        for line in tasks.splitlines():
            name, _, task = line.strip(" -*").partition(":")
            name = re.sub(r"\(.*?\)", "", name).strip(" *`")
            if name in seats and task.strip():
                self.tasks[name] = task.strip(" *")

    def work(self):
        random.seed(0)
        pump = threading.Thread(target=self.pump, daemon=True)
        pump.start()
        while self.round < self.rounds and not os.path.exists(self.folder + "/STOP"):
            if self.round and not os.path.exists(f"{self.public}/page{self.round}.md"):
                self.digest()
            self.turn()
            self.round += 1
            self.play()
        if not os.path.exists(self.folder + "/STOP"):
            self.finals()
        self.over = True
        pump.join()

    def finals(self, most=3):
        """The best three of the team, the best three of those who worked alone (two of one group at most), the members of each side's best joint answer and where everybody
        started learn anew from other seeds; the sealed exam is opened once, for them only."""
        self.write(kind="event", text="finals")
        seeds, most = getattr(self.judge, "FINALS", (101, 102)), getattr(self.judge, "MOST", most)
        self.race()
        good, some = sorted((t for t in self.tries if t.get("score") is not None and t.get("later")), key=lambda t: t["score"]), []  # nobody gets here on one lucky run
        for alone in (False, True):
            side = [t for t in good if bool(self.groups.get(t["group"], {}).get("alone")) == alone]
            side = [t for k, t in enumerate(side) if t.get("made", t["id"]) not in [x.get("made", x["id"]) for x in side[:k]]]
            side = [t for k, t in enumerate(side) if sum(x["group"] == t["group"] for x in side[:k]) < 2]
            some += side[:most]
        if hasattr(self.judge, "together"):
            crowds = {("alone" if alone else "team"): self.joint([t["id"] for t in self.tries if t.get("score") is not None and bool(self.groups.get(t["group"], {}).get("alone")) == alone]) for alone in (False, True)}
            self.write(kind="event", text="joint answers: " + "; ".join(f"{k} {' '.join('#' + str(i) for i in c)} {m:.4f}" for k, (c, m) in crowds.items()), crowds={k: c for k, (c, _) in crowds.items()})
            some += [t for t in self.tries if t["id"] in sum((c for c, _ in crowds.values()), []) and t["id"] not in [x["id"] for x in some]]
        start = f"{self.private}/tries/0000"
        os.makedirs(start, exist_ok=True)
        shutil.copyfile(f"{HERE}/problems/{self.problem}/start.py", start + "/solution.py")
        self.anew([(t["id"], s) for t in some + [dict(id=0)] for s in seeds], getattr(self.judge, "FINAL", "open+sealed"), "final")

    def race(self, tell=None):
        """The leading tries of the team, and of those who work alone, learn once more from another seed; the better half of each side once more again. Seeds 201 and 202."""
        most = getattr(self.judge, "RACE", 6)  # a judge that takes long says how many
        good, sides = sorted((t for t in self.tries if t.get("score") is not None), key=lambda t: t["score"]), []
        for alone in (False, True):
            side = [t for t in good if bool(self.groups.get(t["group"], {}).get("alone")) == alone]
            sides.append([t for k, t in enumerate(side) if t.get("made", t["id"]) not in [x.get("made", x["id"]) for x in side[:k]]][:most])
        self.anew([(t["id"], 201) for side in sides for t in side if not t.get("later")], "open", "again", tell)
        self.anew([(t["id"], 202) for side in sides for t in sorted(side, key=lambda t: t["score"])[: most // 2] if len(t.get("later", [])) < 2], "open", "again", tell)

    def anew(self, jobs, exams, kind, tell=None):
        """jobs: [(number of the try, seed)], each learned once more on the next free card."""
        free, fits, door = list(self.cards), getattr(self.judge, "fits", lambda solution, card: True), threading.Lock()

        def one(job):
            i, seed = job
            home, card = f"{self.private}/tries/{i:04d}", None
            own = f"{home}/{kind}-{seed}"
            while card is None:
                with door:
                    card = next((c for c in free if fits(home + "/solution.py", c)), None)
                    if card is not None:
                        free.remove(card)
                if card is None:  # it needs a card that is busy
                    time.sleep(1)
            try:
                os.makedirs(own, exist_ok=True)
                shutil.copyfile(home + "/solution.py", own + "/solution.py")
                r = self.judge.judge(own + "/solution.py", exams, self.seconds, card, seed)
                for e, m in zip(exams.split("+"), (r, *(r.get(e, {}) for e in exams.split("+")[1:]))):
                    if m.get("off") is not None:
                        np.save(f"{own}/off-{e}.npy", m["off"])
                    if m.get("says") is not None:
                        np.save(f"{own}/says-{e}.npy", m["says"])
                    self.write(kind=kind, id=i, seed=seed, exam=e, score=m.get("score"), share=m.get("share"), right=m.get("right"), lines=m.get("lines", [])[:4])
                    if tell and not self.groups[next(t for t in self.tries if t["id"] == i)["group"]].get("alone"):
                        with open(tell, "a") as f:
                            f.write(json.dumps(dict(id=i, seed=seed, score=m.get("score"))) + "\n")
            finally:
                free.append(card)

        with ThreadPoolExecutor(len(self.cards)) as hands:
            list(hands.map(one, jobs))
