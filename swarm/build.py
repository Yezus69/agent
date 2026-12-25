"""One team, one brain. Agents of three houses work together on the same program: a core and the parts hung into it.
Everybody thinks alone first; a lead who does none of the work gives out the jobs, so that nothing is done twice; from then on all is open to all, and they talk to each other.
Every run of the judge tests many parts at once, each switched on in some of the lives by lot (worth.py). What looks good there goes into a second test on other questions, a few at a time, each against the brain without it and against its own control, once an agent
of another house has read it. What holds joins the brain, and everybody goes on from there. Rounds are short, heads are clean, what is known stands in files."""
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from . import minds
from .worth import versus, weigh

HERE = os.path.dirname(os.path.abspath(__file__))
OFTEN, MOST = 0.2, 14  # in what share of the lives a new part is on; how many are tested at once
LIKELY, SURE, ENOUGH = 0.85, 0.95, 100  # how likely it must help before it goes into the second test; how sure it must be there to join, after at least so many lives with it
OTHER = 0.99  # how sure a gain in the second kind of life alone must be, for a part that does no harm in the first
SMALL = 0.05  # a part that hardly brings as much as this leaves the second test
SHARE = dict(alone=0.7, sieve=0.3, core=0.15, slow=0.2)  # of the card time, when there is something of each kind to test
TOGETHER = 4  # so many at once in the second test: each is on at one of the two times a question is asked, so that four cost what one would
THINK, LEAD, PAGE = 6, 4, 12  # minutes: for the proposals, for the lead, for the page between rounds
COMPANY, WAIT = 5, 8  # after the jobs are given out the cards wait until so many parts are in, but no longer than so many minutes
SAY, KNOWN = 130, 550  # words of a message; of the page of what is known
SLOW, ALL = 12, 60  # milliseconds a part may take of a beat; all of them together
NO = "Whether it helps is not for you to say: the lives decide that. Say no only if it leans on something particular to these games, if a body uses what it has not lived through itself, if it changes anything in bodies where it is off, or if it is broken or never does anything. If you only doubt why it helps, say yes and put the doubt into the why: it will stand beside the result."
SEEN = "Aim high: of the parts that bring 12 points of 100 the cards find more than half within the hour, of those that bring 8 two in five, of those that bring 3 one in ten. A tweak that brings two or three is not worth handing in; what makes questions possible that nobody has ever made is."
COMMANDS = ("propose", "dry", "part", "drop", "learn", "verdict", "tell", "board", "losses", "wait")


class Build:
    def __init__(self, folder, problem, seats, rounds, minutes, cards, floor=15.0, settle=30, finals=3):
        """seats: ["claude-1", "codex-1", ..]. floor: percent of each plan's week that is never touched. settle: minutes the cards go on after the last round, until every part has its verdict; costs hardly a token. finals: how often the brain now and the brain of the first day play each at the end"""
        self.folder, self.problem, self.seats, self.rounds, self.minutes, self.cards, self.floor, self.settle, self.finals = folder, problem, seats, rounds, minutes, cards, floor, settle, finals
        self.home = f"{HERE}/problems/{problem}"
        sys.path.insert(0, self.home)
        import judge

        self.judge, self.open, self.brain = judge, folder + "/open", folder + "/open/brain"
        for d in ("rooms", "logs", "private/runs", "private/learn", "open/runs", "open/parts", "open/brain/parts", *[f"inbox/{s}" for s in seats]):
            os.makedirs(f"{folder}/{d}", exist_ok=True)
        os.chmod(folder + "/private", 0o700)
        if not os.path.exists(self.brain + "/.git"):
            shutil.copyfile(self.home + "/brain.py", self.brain + "/brain.py")
            self.git("init", "-q"), self.save("The brain everybody starts from", "judge")
            shutil.copyfile(self.brain + "/brain.py", folder + "/private/first.py")
        self.brief = open(self.home + "/BRIEF.md").read()
        self.goal = next(l for l in self.brief.splitlines() if l.startswith("GOAL:"))
        self.lock, self.rows, self.lives, self.parts, self.jobs, self.partner, self.seen, self.learns = threading.RLock(), [], [], {}, {}, {}, {}, []
        self.round, self.ends, self.over, self.block, self.going, self.waiters, self.asked, self.thoughts, self.told, self.given_at = 0, 0.0, False, [], {}, [], {}, [], True, 0.0
        for name, keep in (("record", self.keep), ("lives", self.lives.append)):
            if os.path.exists(f"{self.open}/{name}.jsonl"):
                for line in open(f"{self.open}/{name}.jsonl"):
                    keep(json.loads(line))
        self.made = max([r["id"] for r in self.rows if r["kind"] == "run"] + [int(d) for d in os.listdir(folder + "/private/runs")], default=0)
        for s in seats:  # what was being dealt with when the team was stopped is dealt with again
            for name in os.listdir(f"{folder}/inbox/{s}"):
                if name.endswith(".doing"):
                    os.rename(f"{folder}/inbox/{s}/{name}", f"{folder}/inbox/{s}/{name[:-6]}")

    # ---- the record: everything that happens, open to all

    def git(self, *a, who="judge"):
        return subprocess.run(["git", "-C", self.brain, "-c", f"user.name={who}", "-c", f"user.email={who}@swarm", *a], capture_output=True, text=True).stdout

    def save(self, text, who):
        self.git("add", "-A"), self.git("commit", "-q", "-m", text, who=who)

    def write(self, **row):
        row = dict(at=time.strftime("%H:%M:%S"), round=self.round) | row
        with self.lock:
            with open(self.open + "/record.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            self.keep(row)
        return row

    def keep(self, r):
        """What a row changes. A team that was stopped finds itself again by reading its record from the start"""
        self.rows.append(r)
        k, p = r["kind"], self.parts.get(r.get("name"))
        if k == "part":
            self.parts[r["name"]] = dict(r, state="held" if r.get("control") else "in", yes=None, said="", asked=0)
        elif k in ("join", "out", "alone") and p:
            p |= dict(state={"join": "brain", "out": "out", "alone": "alone"}[k], why=r.get("text", ""))
        elif k == "back" and p:
            p |= dict(state="in", yes=None, asked=0)
        elif k == "verdict" and p:
            p |= dict(yes=r["yes"], said=r["text"], by=r["who"])
        elif k == "job":
            self.jobs[r["who"]], self.partner[r["who"]] = r["text"], r.get("partner")
        elif k == "learning":
            self.learns.append(r)
        elif k == "learn":
            self.learns = [x for x in self.learns if x["id"] != r.get("id")]
        elif k == "event" and re.match(r"round \d+ (over|stopped)", r["text"]):
            self.round = r["round"]

    def tell(self, to, text, who="judge"):
        self.write(kind="say", who=who, to=to, text=" ".join(str(text).split()[: SAY * (2 if who == "judge" else 1)]))

    def news(self, who):
        """What was said to this agent, or to all, since it last looked"""
        with self.lock:
            new = [r for r in self.rows[self.seen.get(who, 0) :] if r["kind"] == "say" and r["to"] in (who, "all") and r["who"] != who]
            self.seen[who] = len(self.rows)
            json.dump(self.seen, open(self.folder + "/private/seen.json", "w"))
        return "\n".join(f"[{r['at']} {r['who']} to {'you' if r['to'] == who else 'all'}] {r['text']}" for r in new)

    # ---- what the parts are worth

    def stand(self):
        """-> {part: dict(all=, alone=, more=)}: all lives of the sieve; those of the second test, where it is one of a few ("alone" in the record); and the other kind of question, if the judge has one"""
        first, *more = self.judge.KINDS
        core, there = self.trunk(), {n for n, p in self.parts.items() if p["state"] == "brain" and not p.get("core")}
        now = lambda r: r.get("core") == core and there <= {*r["brain"], *[n for n, on in r["coins"].items() if on]}  # what a part brought to an older brain says nothing about this one: two that do the same help apart and may harm together
        sieve, alone = [r for r in self.lives if r["what"] == "sieve"], [r for r in self.lives if r["what"] == "alone" and now(r)]
        a, b, c = weigh(sieve, first), weigh(alone, first), weigh(sieve + alone, more[0]) if more else {}
        for part, rows in ((a, sieve), (b, alone)):
            for p in part:
                part[p]["on"] = sum(bool(r["coins"].get(p)) for r in rows if r["kind"] == first)
        return {p: dict(all=a.get(p), alone=b.get(p), more=c.get(p)) for p in self.parts}

    def trunk(self):
        """The changed core that has joined, if one has"""
        return next((n for n, p in self.parts.items() if p.get("core") and p["state"] == "brain"), None)

    def rests(self, name):
        """The parts this one cannot do without and of which no version is in the brain yet, newest version of each"""
        there = {n.split("~")[0] for n, p in self.parts.items() if p["state"] == "brain"}
        return [m for m in map(self.name, self.parts[name].get("needs", [])) if m and m.split("~")[0] not in there and self.parts[m]["state"] in ("in", "alone")]

    def controls(self, name):
        key = name.split("~")[0]
        return [n for n, p in self.parts.items() if p["state"] == "held" and p["control"].split("~")[0] == key]

    def readable(self, name, why):
        """Whether an agent of another house has read it and said yes, and all it needs. If nobody has, somebody is asked, once a round. A no throws it out"""
        for n in [*self.rests(name), name]:
            p = self.parts[n]
            if p["yes"] is None and p["asked"] != max(1, self.round):
                p["asked"] = max(1, self.round)
                self.tell(self.partner.get(p["who"]) or "all", f"{n} of {p['who']} looks good ({why}). Read {self.open}/parts/{n}.py and try to break it. {NO} Then ./verdict {n} yes|no \"why\". Without a yes from another house it does not join.")
            if p["yes"] is False:
                self.drop(n, f"read by {p.get('by')}, who says no: {p['said']}")
        return all(self.parts[n]["yes"] for n in [*self.rests(name), name])

    def decide(self):
        """After every run: who is read, who goes into the second test, who joins, who goes"""
        S, say = self.stand(), lambda w: f"{w['gain']:+.3f} ± {w['err']:.3f}, {w['sure']:.0%} likely to help, {w['on']} lives with it"
        for name, p in list(self.parts.items()):
            if p["state"] not in ("in", "alone"):
                continue
            a, b, m = S[name]["all"], S[name]["alone"], S[name]["more"]
            harm = m and m["sure"] < 0.1
            other = m and m["sure"] >= OTHER and m["lives"] >= 60  # it helps in the other kind of life, and does no harm in the first
            if b and b["on"] >= ENOUGH and not harm and (b["sure"] >= SURE or other and b["sure"] >= 0.3):
                if self.readable(name, say(b)):
                    twin = next(((c, S[c]["alone"]) for c in self.controls(name) if S[c]["alone"]), None)
                    self.join(name, f"in the second test {say(b)}" + (f"; on {self.judge.KINDS[1]} {m['gain']:+.3f} ± {m['err']:.3f}" if m else "") + (f"; in the sieve {say(a)}" if a else "") + (f"; its control {twin[0]}: {say(twin[1])}" + (" (it does as well: either what the part was said to do is not why it helps, or these questions cannot tell the two apart)" if twin[1]["gain"] > 0.7 * b["gain"] else "") if twin else ""))
                    return self.decide()  # on this better brain everything else stands differently
            elif b and b["on"] >= ENOUGH and (b["gain"] + 1.3 * b["err"] < SMALL and not other or b["on"] >= 3 * ENOUGH or harm):  # nine to one that it brings less than what is worth the cards
                self.drop(name, f"it did not hold in the second test: {say(b)}" + (f"; harm on {self.judge.KINDS[1]}: {m['gain']:+.3f} ± {m['err']:.3f}" if harm else ""))
            elif p["state"] == "in" and a:
                if a["on"] >= 90 and a["sure"] < 0.1 or a["on"] >= 45 and a["sure"] < 0.04:
                    self.drop(name, f"it does harm: {say(a)}")
                elif a["on"] >= 220 and a["gain"] < 0.015 and not (m and m["sure"] > 0.8):
                    self.drop(name, f"nothing to be seen of it: {say(a)}")
                elif a["on"] >= 40 and (a["sure"] >= LIKELY or m and m["sure"] >= 0.93) and self.readable(name, say(a)):
                    self.write(kind="alone", name=name, text=say(a))
                    self.tell("all", f"{name} of {p['who']} is now in the second test{', against ' + ', '.join(self.controls(name)) if self.controls(name) else ', without a control: who builds one?'}: {say(a)}")
        return S

    def join(self, name, why):
        p = self.parts[name]
        for m in self.rests(name):  # they were tried together
            self.join(m, f"because {name} needs it")
        shutil.copyfile(f"{self.open}/parts/{name}.py", self.brain + "/brain.py" if p.get("core") else f"{self.brain}/parts/{name.split('~')[0]}.py")
        for n, q in list(self.parts.items()):  # the version before it leaves the brain
            if n != name and q["state"] == "brain" and (n.split("~")[0] == name.split("~")[0] or p.get("core") and q.get("core")):
                self.write(kind="out", name=n, who=q["who"], text=f"replaced by {name}, which was better than it")
        self.write(kind="join", name=name, who=p["who"], text=why)
        self.save(f"{name}: {p['idea']}\n\n{why}\nread by {p.get('by')}: {p['said']}", p["who"])
        self.tell("all", f"{name} of {p['who']} has JOINED THE BRAIN: {why}. Build on it: {self.brain}. What is left is now tested on this better brain; what went out on the older one and should help on this one can be handed in again, with the reason.")
        for c in self.controls(name):
            self.write(kind="out", name=c, who=self.parts[c]["who"], text=f"the control of {name}, which has joined")

    def drop(self, name, why):
        self.write(kind="out", name=name, who=self.parts[name]["who"], text=why)
        self.tell(self.parts[name]["who"], f"{name} is OUT: {why}. Ask why before the next idea, and tell the others what it shows.")
        for c in self.controls(name):
            self.write(kind="out", name=c, who=self.parts[c]["who"], text=f"the control of {name}, which is out")

    # ---- the runs

    def next(self, card):
        """The next run for this card: of a block that is under way, or of a new one. A block asks the same questions several times with other parts switched on"""
        fits = lambda r: not r["big"] or self.judge.ROOM.get(card, 0) == max(self.judge.ROOM.get(c, 0) for c in self.cards)
        run = next((r for r in self.block if fits(r)), None)
        if run is None and self.heavy() and not fits(dict(big=True)):
            return None  # a brain that needs the big card is tested there and nowhere else
        if run is None:
            self.block += self.new_block(big=fits(dict(big=True)))
            run = next((r for r in self.block if fits(r)), None)
        if run:
            self.block.remove(run)
        return run

    def new_block(self, big):
        """big: this card may take parts that need the big one. -> [runs]"""
        P, turn = self.parts, sum(1 for r in self.rows if r["kind"] == "block")
        dice, seed = random.Random(len(self.rows)), 1000 + turn
        ready = [n for n, p in P.items() if p["state"] in ("in", "alone") and (big or not any(P[m].get("big") for m in [n, *self.rests(n)]))]
        slow = lambda n: any(P[m].get("big") or P[m].get("clock") for m in [n, *self.rests(n)])
        waits = self.told and self.given_at and time.time() - self.given_at < 60 * WAIT and sum(P[n]["state"] == "in" for n in ready) < COMPANY
        kinds = dict(alone=[n for n in ready if P[n]["state"] == "alone" and not P[n].get("core")], core=[n for n in ready if P[n].get("core")],
            sieve=[n for n in ready if P[n]["state"] == "in" and not P[n].get("core") and not slow(n)] if not waits else [], slow=[n for n in ready if P[n]["state"] == "in" and not P[n].get("core") and slow(n)] if not waits else [])  # fmt: skip
        there = [k for k, v in kinds.items() if v]
        if not there:
            if waits or sum(r["kind"] == "run" for r in self.rows) >= 4:
                return []  # nothing to test
            there = ["sieve"]
        recent = [r for r in self.rows if r["kind"] == "block"][-12:]
        what = min(there, key=lambda k: sum(r.get("cost", 2) for r in recent if r["what"] == k) / SHARE[k])  # whoever had least of the last blocks for its share
        units, runs = self.judge.units(seed), []
        lives = {n: 0 for n in P}
        for r in self.lives:
            for n in r["coins"]:
                lives[n] = lives.get(n, 0) + 1
        if what == "core":
            name = min(kinds[what], key=lives.get)
            runs = [dict(what="alone", parts=[], core=name if on else None, coins={u: {name: on} for u in units}) for on in (True, False)]
        elif what == "alone":
            C, twin = [], {}
            for n in sorted(kinds[what], key=lives.get):  # who has been tested least comes first; two that need the same part, or one the other, do not go together
                if len(C) < TOGETHER and (not C or slow(n) == slow(C[0])) and not {n, *self.rests(n)} & {m for c in C for m in [c, *self.rests(c)]}:
                    C.append(n)
                    twin[n] = next((c for c in self.controls(n) if big or not P[c].get("big")), None)

            def lot(n, before="-"):  # the part, nothing, or its control; at the second time not what it was the first time
                ways = {w: x for w, x in ((n, 0.4), (None, 0.4), (twin[n] or None, 0.2)) if w != before and (w or x == 0.4)}
                return dice.choices(list(ways), list(ways.values()))[0]

            one = {u: {n: lot(n) for n in C} for u in units}
            two = {u: {n: lot(n, one[u][n]) for n in C} for u in units}
            tested = [x for n in C for x in (n, twin[n]) if x]
            runs = [dict(what="alone", parts=list(dict.fromkeys(m for n in tested for m in [*self.rests(n), n])), coins={u: {x: got[u][n] == x for n in C for x in (n, twin[n]) if x} for u in units}) for got in (one, two)]
        else:
            pick, room, ms, bad = [], getattr(self.judge, "MOVES", 0), 0, [n for n in sorted(kinds[what], key=lambda n: P[n].get("dead", 0)) if P[n].get("dead")]
            for n in [n for n in sorted(kinds[what], key=lives.get) if n not in bad[(len(bad) + 1) // 2 :]][:MOST]:  # who has been tested least comes first
                if P[n].get("moves", 0) <= room and ms + P[n].get("ms", 0) <= ALL:
                    pick, room, ms = pick + [n], room - P[n].get("moves", 0), ms + P[n].get("ms", 0)
            pick = list(dict.fromkeys(m for n in pick for m in [*self.rests(n), n]))
            first = {u: {n: dice.random() < OFTEN for n in pick} for u in units}
            second = {u: {n: not first[u][n] and dice.random() < OFTEN / (1 - OFTEN) for n in pick} for u in units}  # never on twice at the same question, so that a hard question weighs on both sides alike
            for c in [*first.values(), *second.values()]:  # a part that needs another is on only where the other is
                for n in pick:
                    if any(not c[m] for m in self.rests(n)):
                        c[n] = False
            runs = [dict(what="sieve", parts=pick, coins=c) for c in (first, second)]
        for r in runs:
            r |= dict(seed=seed, brain=[n for n, p in P.items() if p["state"] == "brain" and not p.get("core")])
            r["big"] = self.heavy() or any(P[n].get("big") for n in [*r["parts"], *([r["core"]] if r.get("core") else [])])
        clock = any(P[n].get("clock") for r in runs for n in [*r["parts"], *([r["core"]] if r.get("core") else [])])
        self.write(kind="block", what=what, parts=runs[0]["parts"] or [runs[0].get("core")], seed=seed, cost=len(runs) * (2 if clock else 1))
        return runs

    def code(self, run, key=""):
        """The brain of this run as one file: the core, what has joined (under its plain name), what is tested (under its name with the version)"""
        core = open(f"{self.open}/parts/{run['core']}.py" if run.get("core") else run.get("first") or self.brain + "/brain.py").read()
        parts = {n.split("~")[0]: open(f"{self.brain}/parts/{n.split('~')[0]}.py").read() for n in run["brain"]}
        parts |= {n: open(f"{self.open}/parts/{n}.py").read() for n in run["parts"]}
        flags = "".join(f"{f} = True\n" for f in ("REAL_TIME", "BIG") if any(self.flag(c, f) for c in [core, *parts.values()]))
        return f"KEY = {key!r}\n{flags}PARTS = {parts!r}\n" + core

    def lots(self, run):
        """{life: the parts that are on in it}. Where a new version of something that has joined is on, the old one is off"""
        out = {}
        for u, c in run["coins"].items():
            on = list(dict.fromkeys(m for n, yes in c.items() if yes and n in self.parts and not self.parts[n].get("core") for m in [*self.rests(n), n]))
            new = {n.split("~")[0] for n in on}
            out[u] = [n.split("~")[0] for n in run["brain"] if n.split("~")[0] not in new] + on
        return out

    def run(self, run, card):
        t, secret = time.time(), run["what"] == "whole"
        with self.lock:
            if not secret:  # something may have joined or gone since this run was planned
                live, had = [n for n, p in self.parts.items() if p["state"] in ("in", "alone", "held")], [*run["parts"], *filter(None, [run.get("core")])]
                run = run | dict(brain=[n for n, p in self.parts.items() if p["state"] == "brain" and not p.get("core")], trunk=self.trunk(), parts=[n for n in run["parts"] if n in live], coins={u: {n: on for n, on in c.items() if n in live} for u, c in run["coins"].items()})
                if had and not [n for n in had if n in live] or run.get("core") and run["core"] not in live:
                    return []
            self.made += 1
            i = self.made
            self.going[i] = run
            room = f"{self.folder}/private/runs/{i:04d}"
            os.makedirs(room, exist_ok=True)
            code = self.code(run, key=f"{random.getrandbits(48):012x} ")
        try:
            open(room + "/solution.py", "w").write(code)
            r = self.judge.pool(room + "/solution.py", self.lots(run), run["seed"], card, **(dict(looks=room + "/looks") if secret else {}))
        except Exception as e:
            r = dict(rows=[], lines=[repr(e)[:300]], broke={}, short="broke")
        finally:
            self.going.pop(i, None)
        gone, whole_run = set(r["broke"]) | set(r.get("stopped", [])), secret or run.get("core") or any(len(c) == 1 and next(iter(c)) in self.parts and self.parts[next(iter(c))].get("core") for c in run["coins"].values())
        dead, rows = all(x.get("cut") for x in r["rows"]), []
        if dead and whole_run and not run.get("again"):  # it may have been the machine and not the brain: once more
            self.write(kind="event", text=f"run {i} ({run['what']}) came to nothing and is made again: {' / '.join(r['lines'])[:300]}")
            return self.run(run | dict(again=True), card)
        if whole_run:  # a brain that crashes has made nothing
            there, kind = {x["unit"] for x in r["rows"]}, getattr(self.judge, "kind", lambda u: self.judge.KINDS[0])
            r["rows"] += [dict(unit=u, kind=kind(u), y=0.0, cut=True, died=True, film="") for u in run["coins"] if u not in there]
        for x in r["rows"]:  # what fell out on the way says nothing in this run. A life that was cut off by the end of the run counts as not made only where whole runs are set against each other
            if not x.get("cut") or whole_run:
                rows.append(x | dict(run=i, seed=run["seed"], core=run.get("trunk"), what=run["what"], coins={n: v for n, v in run["coins"][x["unit"]].items() if n not in gone}, brain=run["brain"]))
        if secret:  # the questions of the last test stay unknown to those who build
            with open(self.folder + "/private/whole.jsonl", "a") as f:
                f.writelines(json.dumps(x) + "\n" for x in rows)
            return rows
        with self.lock:
            self.lives += rows
            with open(self.open + "/lives.jsonl", "a") as f:
                f.writelines(json.dumps(x) + "\n" for x in rows)
        out = f"{self.open}/runs/{i:04d}"
        os.makedirs(out, exist_ok=True)
        open(out + "/marks.txt", "w").write(f"run {i}, {run['what']}, parts {run['parts'] or run.get('core')}, brain {run['brain']}\n" + "\n".join(r["lines"]) + "\n")
        for f in ("log.txt", "trace.pt"):
            if os.path.exists(f"{room}/{f}"):
                shutil.move(f"{room}/{f}", f"{out}/{f}")
        self.write(kind="run", id=i, what=run["what"], parts=run["parts"] or [run.get("core")], short=r.get("short", ""), took=round(time.time() - t), lives=len(rows), broke=list(r["broke"]))
        for line in firsts(self.lives, getattr(self.judge, "MADE", None), only=i):
            self.tell("all", "MADE FOR THE FIRST TIME: " + line)
        with self.lock:
            takes = {n: ms for n, ms in r.get("takes", {}).items() if n in self.parts}
            for name, ms in takes.items():
                self.parts[name] |= dict(ms=ms, slow=self.parts[name].get("slow", 0) + 1 if ms > SLOW else 0)
            for name, why in [*r["broke"].items(), *[(n, f"it takes {ms:.0f} ms of every tenth of a second, in two runs; {SLOW} is the most") for n, ms in takes.items() if self.parts[n]["slow"] > 1]]:
                if name in self.parts and self.parts[name]["state"] in ("in", "alone", "held"):
                    self.drop(name, f"run {i}: {why if len(why) < 600 else '.. ' + why[-600:]}")  # what went wrong stands at the end
            if r.get("late", 0) > 0.05:
                self.tell("all", f"in run {i} {r['late']:.0%} of the answers came later than a tenth of a second, which harms all lives alike: {', '.join(f'{n} {ms:.0f} ms' for n, ms in takes.items())}")
            if dead:  # nobody's name stands on it
                self.tell("all", f"run {i} came to nothing, with {run['parts'] or run.get('core')}: {' / '.join(r['lines'])[:400]}")
                self.blame(run)
            else:
                for n in run["parts"]:
                    if n in self.parts and n not in r["broke"]:
                        self.parts[n]["dead"] = 0
            self.decide()
        return rows

    def blame(self, run):
        """A run that dies and names nobody: suspected are its parts that were in a dead run before or have never lived, or else all. The next runs take only half of the suspects; who lives through a run is cleared; who is left alone goes. (A core that dies has made nothing in all lives of its runs and goes by that.)"""
        here = [n for n in run["parts"] if n in self.parts]
        odd = [n for n in here if self.parts[n].get("dead") or not any(r["coins"].get(n) for r in self.lives)] or here
        for n in odd:
            self.parts[n]["dead"], self.parts[n]["deaths"] = self.parts[n].get("dead", 0) + 1, self.parts[n].get("deaths", 0) + 1
            if len(odd) == 1 and self.parts[n]["dead"] >= 2 or self.parts[n]["deaths"] >= 8:
                self.drop(n, f"runs with it die, {self.parts[n]['deaths']} so far, the last one with no other newcomer in it")

    def flag(self, code, name):
        return self.judge.says(code, name) if hasattr(self.judge, "says") else bool(re.search(rf"^{name} = True", code, re.M))

    def heavy(self):
        """Whether the brain itself needs the big card by now"""
        return any(p.get("big") for p in self.parts.values() if p["state"] == "brain")

    def safe(self, what):
        try:
            return what()
        except Exception as e:
            self.write(kind="event", text=f"something went wrong beside the runs: {e!r} at {traceback.extract_tb(e.__traceback__)[-1]}")

    def pump(self):
        with ThreadPoolExecutor(len(self.cards) + 1) as hands, ThreadPoolExecutor(4) as aside:
            free, busy, naps = list(self.cards), [False], 0.0
            while not self.over or self.going:
                self.safe(lambda: self.box(aside))
                for card in list(free) if not self.over and time.time() > naps else ():
                    run = None
                    try:
                        with self.lock:
                            run = self.next(card)
                    except Exception as e:
                        self.write(kind="event", text=f"no run could be made: {e!r} at {traceback.extract_tb(e.__traceback__)[-1]}")
                        naps = time.time() + 20
                    if run is None:
                        continue
                    free.remove(card)
                    self.going[-card - 1] = run  # so that nobody thinks the cards are idle before it has its number
                    hands.submit(self.safe, lambda r=run, c=card: (self.going.pop(-c - 1, None), self.run(r, c))).add_done_callback(lambda _, c=card: free.append(c))
                if self.learns and not busy[0] and not self.over:
                    busy[0] = True
                    hands.submit(self.safe, lambda a=self.learns[0]: self.learn(a)).add_done_callback(lambda _: busy.__setitem__(0, False))
                self.safe(self.wake)
                time.sleep(0.3)

    # ---- what the agents ask

    def box(self, aside):
        """Every agent has a box of its own that nobody else can write to: whose box it is, says who asks"""
        slips = sorted((name, who) for who in self.seats for name in os.listdir(f"{self.folder}/inbox/{who}") if name.endswith(".json"))
        for name, who in slips:
            path = f"{self.folder}/inbox/{who}/{name}"
            os.rename(path, path + ".doing")
            try:
                ask = json.load(open(path + ".doing"))
                if not re.fullmatch(r"[0-9a-f]{8}", str(ask.get("ticket"))) or not re.fullmatch(rf"r\d+-{re.escape(who)}", os.path.basename(str(ask.get("room")))) or not isinstance(ask.get("args"), list):
                    raise ValueError("a slip nobody can read")
                ask |= dict(who=who, room=f"{self.folder}/rooms/{os.path.basename(ask['room'])}", args=[str(x) for x in ask["args"]])
            except Exception as e:
                self.write(kind="event", text=f"slip {name} of {who}: {e!r}")
                os.rename(path + ".doing", path + ".bad")
                continue
            done = lambda p=path: os.rename(p + ".doing", p + ".seen")
            if ask["kind"] == "part":
                aside.submit(self.safe, lambda a=ask, d=done: (self.hand_in(a), d()))
            else:
                self.safe(lambda: self.receive(ask)), done()

    def reply(self, ask, text):
        fresh = self.news(ask["who"])
        path = f"{ask['room']}/in/{ask['ticket']}"
        with open(path + ".part", "w") as f:
            f.write(text + (f"\n\nNEWS FOR YOU\n{fresh}" if fresh else "") + f"\n\n{self.goal}\n{max(0, self.ends - time.time()) / 60:.0f} minutes left in this round.")
        os.rename(path + ".part", path)

    def receive(self, ask):
        who, kind, a = ask["who"], ask["kind"], ask["args"]
        if kind == "board":
            self.reply(ask, self.board())
        elif kind == "losses":
            self.reply(ask, self.losses())
        elif kind == "tell":
            if len(a) < 2 or a[0] not in [*self.seats, "all"]:
                return self.reply(ask, f"./tell NAME|all \"...\": {', '.join(self.seats)} or all")
            self.tell(a[0], " ".join(a[1:]), who)
            self.reply(ask, "said")
        elif kind == "propose":  # nobody sees another's before all have spoken
            self.thoughts += [dict(kind="propose", who=who, text=" ".join(text.split()[:90])) for text in a[:3]]
            self.asked[who] = ask
        elif kind == "wait":
            self.waiters.append((ask, time.time(), sum(r["kind"] == "run" for r in self.rows)))
        elif kind == "verdict":
            name = os.path.basename(a[0]).removesuffix(".py") if a else None
            if name not in self.parts or len(a) < 3 or a[1] not in ("yes", "no") or self.parts[name]["state"] not in ("in", "alone"):
                return self.reply(ask, './verdict PART~VERSION yes|no "why", for the very version you have read. In the test are ' + ", ".join(n for n, p in self.parts.items() if p["state"] in ("in", "alone")))
            if self.parts[name]["who"].split("-")[0] == who.split("-")[0]:
                return self.reply(ask, f"{name} was made by your own house; another house has to read it")
            self.write(kind="verdict", name=name, who=who, yes=a[1] == "yes", text=" ".join(" ".join(a[2:]).split()[:120]))
            self.tell(self.parts[name]["who"], f"{who} has read {name} and says {a[1]}: {' '.join(a[2:])}", who)
            self.reply(ask, "noted")
        elif kind == "drop":
            name = self.name(a[0]) if a else None
            if not name or self.parts[name]["who"] != who or self.parts[name]["state"] not in ("in", "alone", "held"):
                return self.reply(ask, './drop PART "why": takes a part of your own out of the test')
            with self.lock:
                self.drop(name, f"withdrawn by {who}: {' '.join(a[1:])[:300]}")
            self.reply(ask, "it is out")
        elif kind == "learn":
            code = self.file(ask, a[0]) if a else None
            if not code:
                return self.reply(ask, "./learn FILE.py: the file must lie in your folder")
            if bad := self.judge.forbidden(open(code).read()):
                return self.reply(ask, bad)
            key, i = re.sub(r"\W", "_", os.path.basename(code).removesuffix(".py").lower()), 1 + sum(r["kind"] == "learning" for r in self.rows)
            shutil.copyfile(code, f"{self.folder}/private/learn/{i:03d}-{key}.py")
            self.write(kind="learning", id=i, who=who, name=key)
            self.reply(ask, f"queued, {len(self.learns) - 1} before it; it runs beside the games on the big card, at most {self.judge.LEARN} minutes, and you get a message when it is over")
        else:
            self.reply(ask, f"no such command: {kind}")

    def name(self, text):
        """The newest version of a part by its plain name"""
        key = os.path.basename(text).removesuffix(".py").split("~")[0]
        return max((n for n in self.parts if n.split("~")[0] == key), key=lambda n: int(n.split("~")[1]), default=None)

    def file(self, ask, name):
        room = os.path.realpath(ask["room"])
        code = os.path.realpath(os.path.join(room, name))
        return code if code.startswith(room + "/") and os.path.isfile(code) else None

    def hand_in(self, ask):
        try:
            who, a, opt = ask["who"], list(ask["args"]), {}
            for k in ("hope", "control"):
                if f"--{k}" in a[:-1]:
                    j = a.index(f"--{k}")
                    opt[k] = a[j + 1]
                    del a[j : j + 2]
            code = self.file(ask, a[0]) if a else None
            if not code or len(a) < 2:
                return self.reply(ask, './part FILE.py "what it does and what it should bring" [--hope 0.08] [--control PART]; the file must lie in your folder')
            text, key = open(code).read(), re.sub(r"\W", "_", os.path.basename(code).removesuffix(".py").lower())
            core = key == "brain"
            key = f"brain_{who.replace('-', '_')}" if core else key
            if bad := self.judge.forbidden(text):
                return self.reply(ask, bad)
            twin = self.name(opt["control"]) if opt.get("control") else None
            if opt.get("control") and not twin:
                return self.reply(ask, f"--control names the part it is the control of; there is no {opt['control']}")
            needs = re.findall(r"[\"'](\w+)[\"']", (re.search(r"^\s*NEEDS\s*=\s*(.*)$", text, re.M) or [0, ""])[1])
            if lack := [n for n in needs if not self.name(n)]:
                return self.reply(ask, f"it needs {', '.join(lack)}, which nobody has handed in yet")
            ok, says = self.judge.dry(code, [f"{self.open}/parts/{self.name(n)}.py" for n in needs], core)
            if not ok:
                return self.reply(ask, f"it has not been taken in:\n{says}")
            with self.lock:
                old = self.name(key)
                if old and self.parts[old]["who"] != who:
                    return self.reply(ask, f"there is a part {old} by {self.parts[old]['who']} already: take another name, or work on it together with its maker")
                name = f"{key}~{1 + (int(old.split('~')[1]) if old else 0)}"
                shutil.copyfile(code, f"{self.open}/parts/{name}.py")
                if old and self.parts[old]["state"] in ("in", "alone", "held"):
                    self.write(kind="out", name=old, who=who, text=f"replaced by {name}")
                hope = re.fullmatch(r"[+-]?[\d.]+", opt.get("hope", ""))
                moves = int((re.search(r"^\s*MOVES\s*=\s*(\d+)", text, re.M) or [0, 0])[1])
                self.write(kind="part", name=name, who=who, idea=" ".join(" ".join(a[1:]).split()[:60]), hope=float(hope[0]) if hope else None, needs=needs, moves=min(16, moves), core=core, big=self.flag(text, "BIG"), clock=self.flag(text, "REAL_TIME"), control=twin)
            p = self.parts[name]
            self.tell("all", f"new {'control of ' + twin if twin else 'part'} {name} by {who}: {p['idea']} ({self.open}/parts/{name}.py)", who)
            self.reply(ask, f"{says}\n{name} is in. " + (f"It waits until {twin} looks good; then both go into the second test, side by side." if twin else "A changed core is tried against the brain itself, the same questions to both." if core else "It is in the sieve from the next block on." + (" It goes by the clock or needs the big card, so its lives come more slowly." if p["big"] or p["clock"] else "")) + f" You need not wait: go on; ./board shows what is known of it so far. Your partner {self.partner.get(who)} reads it.")
        except Exception as e:
            self.reply(ask, f"that went wrong: {e!r}")

    def learn(self, job):
        """A job on the big card: a script that learns something from the lessons and saves out.pt"""
        try:
            words, kept = self.judge.learn(f"{self.folder}/private/learn/{job['id']:03d}-{job['name']}.py", job["name"], max(self.cards, key=lambda c: self.judge.ROOM.get(c, 0)))
        except Exception as e:
            words, kept = repr(e), None
        self.write(kind="learn", id=job["id"], who=job["who"], name=job["name"], kept=kept, text=words[-1500:])
        self.tell(job["who"], f"learning job {job['name']} is over. " + (f"Its weights: PLAY/kept/{os.path.basename(kept)}. " if kept else "It saved no out.pt. ") + "The end of its log: " + words[-900:])

    def wake(self):
        """Whoever waits is woken by a message, by two more runs, or after eight minutes; whoever has proposed, by the lead"""
        runs = sum(r["kind"] == "run" for r in self.rows)
        for x in list(self.waiters):
            ask, since, then = x
            mail = any(r["kind"] == "say" and r["to"] in (ask["who"], "all") and r["who"] != ask["who"] for r in self.rows[self.seen.get(ask["who"], 0) :])
            if mail or runs >= then + 2 or time.time() - since > 480:
                self.waiters.remove(x)
                self.reply(ask, self.board())
        if self.told and self.asked:
            for who, ask in list(self.asked.items()):
                self.asked.pop(who)
                self.reply(ask, self.given(who))

    # ---- what they are shown

    def board(self):
        S, runs = self.stand(), [r for r in self.rows if r["kind"] == "run"]
        f = lambda w, k="on": "-" if not w else f"{w['gain']:+.3f} ±{w['err']:.3f} {w['sure']:4.0%} ({w.get(k, w['lives'])})"
        line = lambda n, p, more="": f"  {more + n:26}{p['who']:10}{f(S[n]['all']):28}{f(S[n]['alone']):28}{f(S[n]['more'], 'lives'):24}{'not yet' if p['yes'] is None else ('yes' if p['yes'] else 'NO') + ' ' + p['by'] + ': ' + p['said'][:80]}\n      {p['idea'][:200]}"
        out = [f"Round {self.round}. {len(runs)} runs so far, {len(self.lives)} lives; {len(self.going)} under way.", "", "THE BRAIN: the core" + "".join(f" + {n} ({p['who']})" for n, p in self.parts.items() if p["state"] == "brain")]
        out += [f"PARTS IN THE TEST: what each adds ({self.judge.UNIT}) ± error, how likely it helps, (lives with it)", f"  {'part':26}{'maker':10}{'in the sieve':28}{'in the second test':28}{'on ' + self.judge.KINDS[1] if len(self.judge.KINDS) > 1 else '':24}read by another house"]
        for n, p in sorted(self.parts.items(), key=lambda x: (x[1]["state"] != "alone", -((S[x[0]]["all"] or {}).get("sure", 0)))):
            if p["state"] in ("in", "alone"):
                out.append(line(n, p))
                out += [f"      its control {c} ({self.parts[c]['who']}): {f(S[c]['alone'])}" for c in self.controls(n)]
        gone = [(n, p) for n, p in self.parts.items() if p["state"] == "out" and not p["why"].startswith(("replaced", "the control"))][-10:]
        out += ["OUT (do not do again)"] + [f"  {n} ({p['who']}): {p['idea'][:110]} | {p['why'][:200]}" for n, p in gone] if gone else []
        out += ["WHO DOES WHAT"] + [f"  {s}: {self.jobs.get(s, 'no job yet')} (partner: {self.partner.get(s)})" for s in self.seats]
        out += ["LAST SAID"] + [f"  [{r['who']} to {r['to']}] {r['text'][:420]}" for r in [r for r in self.rows if r["kind"] == "say" and r["who"] != "judge" and not r["text"].startswith("new ")][-10:]]
        out += [f"Open to all: {self.brain} (the brain, with its history: git log), {self.open}/parts (every part ever handed in), {self.open}/runs/NUMBER (marks.txt, log.txt, trace.pt), record.jsonl, lives.jsonl"]
        return "\n".join(out)

    def losses(self):
        """Where the brain loses, over all lives so far"""
        new = firsts(self.lives, getattr(self.judge, "MADE", None))
        return self.judge.losses([r for r in self.lives if r["what"] in ("sieve", "alone") and not r.get("cut")]) + ("\n\nMADE FOR THE FIRST TIME while the team worked (that is a new ability, or luck: look at the film)\n" + "\n".join(new) if new else "")

    def given(self, who):
        others = "\n".join(f"  {s}: {self.jobs.get(s, '-')} (partner: {self.partner.get(s)})" for s in self.seats if s != who)
        said = "\n".join(f"  [{r['who']}] {r['text']}" for r in self.rows if r["kind"] == "propose" and r["round"] == self.round)
        reads = [s for s in self.seats if self.partner.get(s) == who]
        return f"YOUR JOB: {self.jobs.get(who)}\nYour partner: {self.partner.get(who)}, of another house, who reads what you make and tries to break it. You do the same for {', '.join(reads) or 'whoever asks'}: talk to them now about what would prove them wrong, and build the strongest control for their claim.\n\nTHE OTHERS\n{others}\n\nALL PROPOSALS\n{said}"

    # ---- a round

    def words_for(self, who, room, times):
        page = open(self.open + "/page.md").read() if os.path.exists(self.open + "/page.md") else ""
        job = self.jobs.get(who) if self.told and any(r["kind"] == "job" and r["who"] == who and r["round"] == self.round for r in self.rows) else None
        mail = self.news(who) if self.round > 1 or times > 1 else ""
        first = f"""You come into a round that is under way{'; another sat here before you, its files are in the folder' if times > 1 else ''}. {self.given(who)}""" if job else f"""First ALONE, for at most {THINK} minutes: ./losses, the films of what it does not make, the runs, and ./board for what is in the test already. Then ./propose "..." "..." with one to three proposals, each in one breath: what goes wrong and why, what would mend it, what result would prove you wrong. Do not ask what others think before. The command waits until all have proposed; then a lead who does none of the work merges what is double, and you get your job, your partner and everybody else's."""
        return f"""{self.brief}
{f'''
# What the team knows (written from the record by a mind that did none of the work)

{page}
''' if page else ''}
# The team

You are {who}, one of {len(self.seats)} agents of three houses who build ONE brain together: {', '.join(self.seats)}. You do not compete. What counts is what the brain can do when the round is over, whoever made it: use what others found, give what you find, ask when somebody knows better, and tell a partner plainly when something is wrong.
Round {self.round} of {self.rounds}, {self.minutes:.0f} minutes. After it your memory of it is gone; what is not handed in or told is lost.{f'''

Said to your seat since the last round:
{mail}''' if mail else ''}

{first}

How the work goes:
- You hand in PARTS, not whole players. The brain is {self.brain}/brain.py; its class Base says where a part can be hung in and what it gets to see. One file, one cause, one class Part(Base). What another part knows you can use (NEEDS).
- Every run tests many parts at once: each is on in a fifth of the lives, by lot, and the judge works out from all lives together what each adds, with its error. So nobody waits for a run of his own: hand in, go on, look at ./board now and then. About {60 * len(self.cards) / self.judge.TAKES * 60:.0f} quick runs come back in an hour. The cards are the scarce thing, not you: a part that has been thought through, dry run and read by its partner before it goes in is worth more than three quick ones; every new version starts its count from nothing. {SEEN}
- What is {LIKELY:.0%} likely to help goes into the second test, once your partner has read it: other questions, at most {TOGETHER} parts at a time, each on in about half of the lives and its control in some of the others. What holds there joins the brain, and all go on from there.
- For what you claim there has to be a control: the same part with its supposed cause taken out (the memory shuffled, another sign instead of the right one). Your partner builds the strongest one and hands it in with --control PART; it costs nothing until the part itself looks good. If it does as well, the explanation was wrong, and that is worth telling.
- Things that LEARN count more than rules of thumb: weights trained on the lessons (./learn), or knowledge a body gathers in its own life and uses for the next try. A body may use only what it has lived through itself: in the end one body plays alone.
- Look at the pictures and into trace.pt before you explain anything. A number without a film has fooled us before.

Your folder is {room}. The commands in it (each answer brings what others have said to you):
  ./losses                          what the brain does not make, over all lives, with films
  ./propose "..." ["..." "..."]     your proposals, once, at the beginning
  ./dry FILE.py [OTHERPART.py]      does it run, and does it leave the bodies alone where it is off? on the processor, half a minute
  ./part FILE.py "what it does and what it should bring" [--hope 0.08] [--control PART]     hands it in; under the same name it takes the place of the old one. A file named brain.py is a changed core
  ./drop PART "why"                 takes one of your own out of the test
  ./learn FILE.py                   a script that learns, on the big card, at most {self.judge.LEARN} minutes; what it saves as out.pt becomes PLAY/kept/FILE.pt for all
  ./tell NAME|all "..."             say something: a finding with its number, a question, an answer, a warning
  ./verdict PART~VERSION yes|no "why"   about a part of another house you have read. {NO}
  ./board                           the brain, all parts and what they add, who does what, what was said
  ./wait                            sleep until somebody says something to you or two more runs are back
You have no graphics card yourself; the processor is fine for reading traces and small sums ({self.judge.VENV}/bin/python, 4 threads, 8 GB).
When your part is in: read your partner's, look at films, write the next one. Do not stop before the round is over; when little time is left, ./tell all what you learned and what should come next. No reports, no plans, nothing but this goal. Never send anything about this project or its owner to any site.
"""

    def reads(self):
        data = getattr(self.judge, "DATA", None)
        return [HERE, self.open, *([data + "/public"] if data else []), *getattr(self.judge, "READ", [])]

    def enter(self, x):
        who, name, room, _, times = x
        x[4] = times + 1
        x[3] = minds.start(who.split("-")[0], room, self.words_for(who, room, x[4]), f"{self.folder}/logs/{name}-{x[4]}.jsonl", read=self.reads(), write=[f"{self.folder}/inbox/{who}"])

    def count(self, x, cut=False):
        words, wrote, read, bad = minds.said(x[0].split("-")[0], f"{self.folder}/logs/{x[1]}-{x[4]}.jsonl")
        self.write(kind="shift", who=x[0], wrote=wrote, read=read, cut=cut, bad="" if cut else str(bad)[-300:], last=" ".join(str(words).split()[:60]))

    def catch_up(self):
        """What was said and not read, while somebody sat there or nobody, is told to whoever sits there next"""
        old = json.load(open(self.folder + "/private/seen.json")) if os.path.exists(self.folder + "/private/seen.json") else {}
        self.seen = {s: self.seen.get(s, old.get(s, 0)) for s in self.seats}

    def play(self):
        """One round: everybody thinks, the lead gives out the work, everybody builds."""
        self.catch_up()
        self.ends, used, inside, self.told, self.asked, self.thoughts = time.time() + self.minutes * 60, minds.meters(), [], False, {}, []
        self.write(kind="event", text=f"round {self.round} begins")
        for who in self.seats:
            house, name = who.split("-")[0], f"r{self.round}-{who}"
            if used.get(house) is not None and used[house] > 100 - self.floor:
                self.write(kind="event", text=f"{who} stays out: its week is used up to the owner's share")
                continue
            room = f"{self.folder}/rooms/{name}"
            os.makedirs(room + "/in", exist_ok=True)
            me = json.dumps(dict(who=who, room=room, inbox=f"{self.folder}/inbox/{who}", dry=self.home + "/dry.py", python=self.judge.VENV + "/bin/python"))
            for c in COMMANDS:
                open(f"{room}/{c}", "w").write(f"#!/bin/sh\nexec python3 {HERE}/hand.py {c} '{me}' \"$@\"\n")
                os.chmod(f"{room}/{c}", 0o755)
            inside.append([who, name, room, None, 0])
        here = [x[0] for x in inside]
        for x in inside:
            self.enter(x)
        lead, begun = None, time.time()
        while time.time() < self.ends and not os.path.exists(self.folder + "/STOP"):
            if lead is None and here and (len(self.asked) >= len(here) or time.time() - begun > 60 * THINK + 45 and self.asked):
                lead = threading.Thread(target=self.safe, args=(lambda: self.lead(here),))
                lead.start()
            for x in inside:
                if x[3].poll() is not None and self.ends - time.time() > 240 and x[4] < 5:  # it stopped early: a fresh one goes on in its place
                    self.safe(lambda: (self.count(x), self.enter(x)))
            time.sleep(1)
        for x in inside:
            done = x[3].poll() is not None
            minds.stop(x[3]), self.count(x, cut=not done)
        self.waiters.clear(), self.asked.clear()
        for r in () if self.told else self.thoughts:  # it was stopped before the lead had them
            self.write(**r)
        self.told = True
        self.write(kind="event", text=f"round {self.round} {'stopped' if os.path.exists(self.folder + '/STOP') else 'over'}", meters=minds.meters(), before=used)

    def lead(self, here):
        """A mind that does none of the work merges the proposals and gives everybody one job and a partner of another house"""
        room, said = f"{self.folder}/rooms/lead{self.round}", list(self.thoughts)
        os.makedirs(room, exist_ok=True)
        for r in said:
            self.write(**r)
        open(room + "/proposals.md", "w").write("\n".join(f"- {r['who']}: {r['text']}" for r in said))
        open(room + "/losses.md", "w").write(self.losses()), open(room + "/board.md", "w").write(self.board())
        house, jobs = {s: s.split("-")[0] for s in here}, {}
        text = f"""{self.brief.split(chr(10) + '## ')[0]}

# Your part

You lead {len(here)} agents of three houses for one round of {self.minutes:.0f} minutes: {', '.join(here)}. You do none of the work yourself. Each has looked, alone, at where the brain fails, and proposed what to do: {room}/proposals.md. Beside it losses.md (what the brain does not make, over all lives) and board.md (the parts that are being tested, what is out); what the team knows is in {self.open}/page.md if there is one; the parts are in {self.open}/parts, films and traces in {self.open}/runs. Look into them where it decides something.

Give every agent ONE job. Merge what is double and give it to whoever saw most of it. Where two explanations of the same failure compete, give them to two houses and name the case in which they foresee opposite things. At least a third of the jobs are about something that learns (weights from the lessons, or what a body finds out in its own life and uses at the next try), not about a rule of thumb. At least a third of them go to questions nobody has made yet, on top in losses.md: that is where an ability is missing, and one of those made is worth more than a few more of the easy ones. Nothing that is out or in the test already, except to finish something there that is close to holding. {SEEN} Every job must be a part that can be handed in within twenty minutes, after which the next one follows from what was found; big things are cut so that several agents make pieces that fit together (say who uses what of whom). For each a partner of another house who reads it and builds the strongest control; everybody is the partner of exactly one, as far as the houses allow.

Write {room}/jobs.json: {{"{here[0]}": {{"job": "at most 80 words, so plain that it can begin at once", "partner": "{next((s for s in here if house[s] != house[here[0]]), here[-1])}"}}, ...}} for all of them. You have {LEAD} minutes and are stopped after that: write a first version after three. Then answer with the one word: written."""
        try:
            for h in ("codex", "fable"):
                p = minds.start(h, room, text, f"{self.folder}/logs/lead{self.round}-{h}.jsonl", read=self.reads())
                try:
                    p.wait(LEAD * 60)
                except Exception:
                    minds.stop(p)
                self.write(kind="shift", who="lead", **dict(zip(("last", "wrote", "read", "bad"), minds.said(h, f"{self.folder}/logs/lead{self.round}-{h}.jsonl"))))
                try:
                    jobs = json.load(open(room + "/jobs.json"))
                    break
                except Exception:
                    continue
        finally:
            for k, s in enumerate(here):
                own = next((r["text"] for r in said if r["who"] == s), "look at ./losses and begin with what costs most")
                j = jobs.get(s) if isinstance(jobs.get(s), dict) else {}
                other = j.get("partner") if j.get("partner") in here and house[j["partner"]] != house[s] else next((o for o in here[k + 1 :] + here[:k] if house[o] != house[s]), None)
                self.write(kind="job", who=s, text=" ".join(str(j.get("job") or own).split()[:100]), partner=other)
            self.told, self.given_at = True, time.time()

    # ---- between rounds and after the last

    def digest(self):
        """A mind that did none of the work reads the record and writes down what is known. The runs go on meanwhile"""
        room = f"{self.folder}/rooms/page{self.round}"
        os.makedirs(room, exist_ok=True)
        open(room + "/board.md", "w").write(self.board()), open(room + "/losses.md", "w").write(self.losses())
        text = f"""{self.brief}

# Your part

A team of {len(self.seats)} agents of three houses has just worked a round on this brain. You did none of the work. Read {self.open}/record.jsonl (everything that was proposed, said, handed in, joined, thrown out), {room}/board.md (what each part adds, with its error), {room}/losses.md (what the brain does not make), the code in {self.open}/parts, and look into runs/NUMBER/trace.pt and the films where it decides something.{f" {self.open}/page.md is the page they started from." if os.path.exists(self.open + '/page.md') else ''}

Write {room}/page.md, at most {KNOWN} words, plain, for agents who begin with a clean head and will read nothing else:
1. What the brain can do now that it could not do at the start, in play, with the number and its error. If nothing, say so.
2. What is settled, with the part that shows it: what helps, what does not, which explanations were wrong. Correct what somebody said and the lives do not bear out. A gain smaller than twice its error is not settled.
3. Where it still loses most, and what is really missing there, as you see it from the films. Not a list: the one or two causes behind most of it.
4. The boldest thing worth trying next that nobody has tried, and the quickest way to find out that it is wrong. Prefer one thing that learns and would make several of the hand-made parts needless.
No rules, no praise, no procedures. You have {PAGE} minutes and are stopped after that: a first page after half of them. Then answer with the one word: written."""
        for h in ("fable", "claude", "codex"):
            p = minds.start(h, room, text, f"{self.folder}/logs/page{self.round}-{h}.jsonl", read=self.reads())
            try:
                p.wait(PAGE * 60)
            except Exception:
                minds.stop(p)
            self.write(kind="shift", who="page", **dict(zip(("last", "wrote", "read", "bad"), minds.said(h, f"{self.folder}/logs/page{self.round}-{h}.jsonl"))))
            if os.path.exists(room + "/page.md"):
                shutil.copyfile(room + "/page.md", self.open + "/page.md")
                shutil.copyfile(room + "/page.md", f"{self.brain}/page.md")
                self.save(f"What is known after round {self.round}", "page")
                break

    def read_it(self, name):
        """When nobody sits at the table any more: one mind of another house reads one part and says yes or no"""
        maker, room = self.parts[name]["who"].split("-")[0], f"{self.folder}/rooms/read-{name.replace('~', '-')}"
        os.makedirs(room, exist_ok=True)
        house = next(h for h in ("codex", "claude", "gemini") if h != maker)
        p = minds.start(house, room, f"""{self.brief}

# Your part

{name}, made by {self.parts[name]['who']}, looks good in the test: {self.open}/parts/{name}.py. It may join the brain ({self.brain}) only if somebody of another house has read it and could not break it. Read it whole and try to break it. It is said to do this: "{self.parts[name]['idea']}". {NO} Write {room}/verdict.json: {{"yes": true or false, "why": "at most 80 words"}}. You have 6 minutes. Then answer with the one word: written.""", f"{self.folder}/logs/read-{name}.jsonl", read=self.reads())
        try:
            p.wait(360)
        except Exception:
            minds.stop(p)
        self.write(kind="shift", who="reader", **dict(zip(("last", "wrote", "read", "bad"), minds.said(house, f"{self.folder}/logs/read-{name}.jsonl"))))
        v = json.load(open(room + "/verdict.json"))
        self.write(kind="verdict", name=name, who=f"{house}-reader", yes=bool(v["yes"]), text=str(v.get("why", ""))[:600])

    def settling(self):
        """The cards go on without the agents until every part has its verdict or the time is over"""
        until, tried = time.time() + 60 * self.settle, {}
        open_ = lambda: [n for n, p in self.parts.items() if p["state"] in ("in", "alone")]
        while time.time() < until and open_() and not os.path.exists(self.folder + "/STOP"):
            name = next((n for n in open_() if self.parts[n]["asked"] and self.parts[n]["yes"] is None and tried.get(n, 0) < 2), None)
            if name:
                tried[name] = tried.get(name, 0) + 1
                self.safe(lambda: self.read_it(name))
            time.sleep(1)

    def measure(self):
        """The one number of the whole: the brain as it is now against the brain of the first day, the same questions to both, questions nobody was ever asked while the team worked, and nobody gets to see them"""
        joined = [n for n, p in self.parts.items() if p["state"] == "brain"]
        if not joined:
            return self.write(kind="whole", text="nothing has joined the brain: it is what it was at the start", joined=[])
        jobs, free, rows, door, times = [], list(self.cards), [], threading.Lock(), self.finals
        for k in range(times):
            units = self.judge.units(2000 + k)
            for now in (True, False):
                jobs.append(dict(what="whole", seed=2000 + k, parts=[], first=None if now else self.folder + "/private/first.py", brain=[n for n in joined if not self.parts[n].get("core")] if now else [], big=now and any(self.parts[n].get("big") for n in joined), coins={u: {"the brain now": now} for u in units}))

        def one(run):
            card = None
            while card is None:
                with door:
                    card = next((c for c in free if not run["big"] or self.judge.ROOM.get(c, 0) == max(self.judge.ROOM.get(x, 0) for x in self.cards)), None)
                    if card is not None:
                        free.remove(card)
                time.sleep(0.3)
            try:
                rows.extend(self.run(run, card))
            finally:
                free.append(card)

        with ThreadPoolExecutor(len(self.cards)) as hands:
            list(hands.map(one, jobs))
        w = {k: versus([r for r in rows if r["kind"] == k], "the brain now") for k in self.judge.KINDS}
        died = {who: len({r["run"] for r in rows if r.get("died") and r["coins"].get("the brain now") == now}) for who, now in (("the brain now", True), ("the brain of the first day", False))}
        self.write(kind="whole", text="; ".join(f"{k}: {v['with']:.3f} now, {v['without']:.3f} on the first day, {v['gain']:+.3f} ± {v['err']:.3f} ({v['sure']:.0%} sure it is better, {v['pairs']} questions, {times} runs each)" for k, v in w.items() if v) + "".join(f"; {n} of {times} runs of {who} died twice and count as nothing made" for who, n in died.items() if n), joined=joined)

    def work(self):
        pump, stop, begun = threading.Thread(target=self.pump, daemon=True), lambda: os.path.exists(self.folder + "/STOP"), time.time()
        self.over = self.round >= self.rounds and self.settle <= 0  # then only the last number is wanted
        pump.start()
        while not self.over and not self.lives and time.time() - begun < 900 and not stop():
            time.sleep(1)  # nobody can look at losses before the brain has played
        while self.round < self.rounds and not stop():
            if self.round and not os.path.exists(f"{self.folder}/rooms/page{self.round}/page.md"):
                self.digest()
            self.round += 1
            self.play()
        self.given_at = 0
        if not stop():
            self.settling()
        self.over = True
        self.block.clear()
        pump.join()
        if not stop():
            self.measure()
            if self.round and not os.path.exists(f"{self.folder}/rooms/page{self.round}/page.md"):
                self.digest()  # the last page knows what came of it all


def firsts(lives, made, few=5, only=None):
    """The questions that were never made in at least so many lives, and then were. made: {kind: the mark above which a question of this kind is made}; only: those that were made first in this run"""
    by, out = {}, []
    for r in lives if made else ():
        if r["kind"] in made and not r.get("cut"):
            by.setdefault(r["unit"], []).append(r)
    for u, L in by.items():
        did = [r for r in L if r["y"] > made[r["kind"]]]
        k = L.index(did[0]) if did else 0
        if k >= few and only in (None, did[0]["run"]):
            on = set.intersection(*[{n for n, x in r["coins"].items() if x} for r in did])
            out.append((len(did), f"{u}, after {k} lives without: {len(did)} of the {len(L) - k} since run {did[0]['run']}, {'each time with ' + ', '.join(sorted(on)) if on else 'with no part in common'}; {did[0].get('film', '')}"))
    return [line for _, line in sorted(out, reverse=True)]


def look(folder):
    """Where a running team stands, in a few lines"""
    R = [json.loads(l) for l in open(folder + "/open/record.jsonl")]
    runs, say, state = [r for r in R if r["kind"] == "run"], [r for r in R if r["kind"] == "say" and r["who"] != "judge"], {}
    for r in R:
        if r["kind"] in ("part", "alone", "join", "out", "back"):
            state[r["name"]] = "control" if r["kind"] == "part" and r.get("control") else "part" if r["kind"] == "back" else r["kind"]
    n = lambda k: sum(v == k for v in state.values())
    return "\n".join([f"{folder}, round {R[-1]['round']}, {R[-1]['at']}: {len(runs)} runs; {n('part')} parts in the sieve, {n('alone')} in the second test, {n('control')} controls waiting, {n('join')} joined, {n('out')} out; {len(say)} messages"] + [f"  {r['at']} {r['kind']} {r.get('name') or r.get('who') or r.get('id') or ''}: {(r.get('text') or r.get('idea') or r.get('short') or f"{r.get('what', '')} {len(r.get('parts', []))} parts")[:160]}" for r in R[-12:]])


def report(folder):
    """What the team did, in a page"""
    R = [json.loads(l) for l in open(folder + "/open/record.jsonl")]
    of = lambda k: [r for r in R if r["kind"] == k]
    P, last = {r["name"]: r for r in of("part")}, {}
    for r in R:
        if r["kind"] in ("part", "alone", "join", "out", "back"):
            last[r["name"]] = r
    out = [f"{folder}: {len(of('run'))} runs, {sum(r['lives'] for r in of('run'))} lives; {len(P)} parts by {len({r['who'] for r in P.values()})} agents; {len([r for r in of('say') if r['who'] != 'judge' and not r['text'].startswith('new ')])} messages between them; {len(of('verdict'))} readings by another house; {len(of('learn'))} learning jobs"]
    out += ["THE BRAIN NOW AGAINST THE FIRST DAY"] + ([f"  {r['at']} {r['text']}" for r in of("whole")] or ["  not measured yet"])
    out += ["JOINED THE BRAIN"] + ([f"  {r['name']} by {r['who']}: {P[r['name']]['idea']}\n      {r['text']}" for r in of("join") if last[r["name"]]["kind"] == "join"] or ["  nothing"])
    lives = [json.loads(l) for l in open(folder + "/open/lives.jsonl")] if os.path.exists(folder + "/open/lives.jsonl") else []
    kinds = sorted({r["kind"] for r in lives}, key=lambda k: -sum(r["kind"] == k for r in lives))
    if kinds:
        a, b = (weigh([r for r in lives if r["what"] == w], kinds[0]) for w in ("sieve", "alone"))
        say = lambda w: f"{w['gain']:+.3f} ± {w['err']:.3f} ({w['sure']:.0%})"
        out += [f"STILL OPEN ({kinds[0]}, in the sieve | in the second test)"] + [f"  {n} by {P[n]['who']}: {say(a[n]) if n in a else '-'} | {say(b[n]) if n in b else '-'}  {P[n]['idea'][:120]}" for n, r in sorted(last.items(), key=lambda x: -a.get(x[0], dict(sure=0))["sure"]) if r["kind"] in ("part", "alone", "back") and not P[n].get("control")]
        out += ["DID THE SIEVE TELL THE TRUTH? (the sieve | the second test)"] + [f"  {n}: {say(a[n])} | {say(b[n])}" for n in b if n in a] if any(n in a for n in b) else []
    made = {"steps": 0.4} if any(r["kind"] == "steps" for r in lives) else None
    out += ["MADE FOR THE FIRST TIME"] + (["  " + x for x in firsts(lives, made)] or ["  nothing"]) if made else []
    out += ["OUT"] + [f"  {n} by {r['who']}: {r['text'][:200]}" for n, r in last.items() if r["kind"] == "out" and not r["text"].startswith(("replaced", "the control"))]
    out += ["TOKENS WRITTEN " + ", ".join(f"{h} {sum(r['wrote'] or 0 for r in of('shift') if r['who'].split('-')[0] == h):,}" for h in ("claude", "codex", "gemini", "lead", "page", "reader"))]
    ends = [r for r in of("event") if r.get("meters")]
    out += [f"WEEK OF EACH PLAN USED: {ends[0]['before']} before, {ends[-1]['meters']} after"] if ends else []
    return "\n".join(out)
