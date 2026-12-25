"""A mixed team that builds one thing together for hours, on graphics cards of its own. For what `swarm build` cannot do: there is no brain yet into which parts could be hung.
Everybody works in one common folder. Heads live briefly: a fresh one takes over from the page, the board and the files. Jobs do not: they run outside of the agents, in a locked room, with the card
and the memory they were given, go on when a head ends, and wake whoever started them."""
import collections
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time

from . import minds
from .minds import HOME, REPO
from .room import SYSTEM, around
from .team import HERE

WORLDS, ENGINE = REPO + "/.claude/worktrees/practice-worlds", REPO + "/runs/lab/worlds/20261223"
GAMES = [WORLDS, *(f"{ENGINE}/{d}" for d in ("bin", "engine", "lib_built"))]
PYTHON = HOME + "/venvs/gpu/bin/python"
THREADS, MEMORY = 42, 25  # of this machine, for every card a team has: three cards' worth, the agents and what lies in /dev/shm have to fit under the cap of the account
ACCOUNT = f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice"  # where the kernel says what the account and each of its jobs hold
ROOM, NEW = 94, 240  # GB the account may hold when a job begins (its cap is 104); seconds in which a job counts with all it asked for
SHIFT, FLOOR, METERS = 45, 15, 1800  # minutes a head lives at most; the share of a plan's week that is never touched; seconds between two looks at the plans

TEXT = """You are {who}, one of the colleagues of one lab: {team}. {lead} leads: gives out the work, keeps page.md true, decides when two do not agree, and works like everybody else. You win or lose together: an idea belongs to all as soon as it is on the board, whoever finds a hole helps to close it, and nobody watches over his own part while another is stuck.

# What it is all for

A brain that gets more intelligent the more it lives: every new game costs it less than the one before. From the picture, with a pad, in real time; Super Mario 64 first, a humanoid in a strange house in the end. The owner: "breakthrough or bust". What would surprise nobody who knows the field is not worth your time; what is made to look better than it is, is worth less than nothing. In the owner's own words: {here}/GOAL.md. What was measured: {here}/FACTS.md. What failed: {repo}/docs/FAILED.md and {repo}/docs/FAILED_SINCE_1217.md. If what you are doing does not lead there, say so on the board and stop doing it.

# Your team's task

{task}

# How you work together

- {work} is your common folder. Only what lies there counts, and what is to be handed in lies in {work}/out, with a README.md of at most one page: what it does, what was measured, how to run it, what does not work. It is a git repository: commit what works. One file has one owner at a time; whoever takes one says so.
- page.md there: what holds now: what is being built, who does what, what was measured, what failed, what comes next. At most one page. {lead} keeps it.
- In your room {room} (where you start) lie four commands. ./say WHO "text": a line on the board, WHO is a colleague or all; everybody can read it, whoever it is addressed to is woken by it. Say what you take, what you found, what you need, what is wrong in the others' work. No politeness, no reports without content. ./board: what is new there, which jobs run, how late it is.
- ./run [--memory 12] [--gb 10] [--minutes 20] [--cards 1] [--on CARD] [--alone] [--wait] --expect "TEXT" NAME COMMAND: everything that uses a graphics card, plays a game or takes longer than a minute. It runs in the common folder, outside of you, and goes on when you stop. --memory is what it needs of the machine's memory in GB, and it is stopped above that; --gb what it needs on the card, where it is put only if that much is free there; --minutes is when it is stopped, so give a training what it needs and let it save on the way; --cards 0 is a job without a card; --on 2 waits for card 2 and takes no other; --alone keeps others from being put on its card while it runs: for the one training everybody is waiting for, one job at a time can have that. --expect: what you think will come out, as a number where there is one. When something else comes out, say so to all and find out why before you go on: what nobody knows yet lies there.{judge} Output: jobs/NAME.log. With --wait you get its end as soon as it is over (after eight minutes at the latest what is there by then); without it you go on, and are woken when it is over. ./halt NAME ends it. All jobs of the team together have {memory} GB of memory, {threads} processor threads and {cards}; what does not fit waits in line. CUDA shows a job only its own card, as number 0; games that draw want the real number: it stands in $CARD.
- You live for {shift:.0f} minutes at the most. Then a fresh head takes your place, which knows only this page, page.md, the board and the files: write down what it has to know. When there is nothing for you to do until a job is over or somebody has answered, just end: you are woken.
- The first thing you do: ./board, then one line to all about what you take that nobody has taken. Read afterwards what you need for that; who reads first and speaks late finds everything taken.
- What matters is read by somebody from another house, who tries to break it, before it is believed.
- The games: {worlds}/games, their Python side {worlds}/yard (yard/stage.py: class Stage; pictures=False runs them without pictures). Copy what you want to change into the common folder. Super Mario 64 itself: {repo}/couch/adapter/sm64.py, started with PYTHONPATH={repo}; no save states there, no manual, and nothing read from its memory except by a judge. /dev/shm is shared with others: touch nothing there that your own games did not make. Python: {python}.
- Nothing about this project or its owner goes to any site.

It is {now}. The team ends at {end}; what is not in {work}/out by then does not count.

# page.md

{page}

# The end of the board

{board}
"""


JUDGE = """
- ./judge FOLDER: the locked judge ({judge}; to be read, not to be changed; its folder sealed/, with Mario's pictures and answers, nobody can open) takes a copy of the brain in this folder and tries it in worlds nobody knows, new ones every time. Everybody hears what it says."""


def doors(judge):
    """What everybody may read of a judge: all of it but its folder sealed/, which only the judge's own run can open. So whoever asks about the exam is counted"""
    return around(judge, judge + "/sealed") if judge else []


def holds(folder):
    """GB held by what runs in this part of the machine, 0 when nobody knows; what the kernel can throw away does not count"""
    try:
        s = dict(l.split() for l in open(folder + "/memory.stat"))
        return (int(s["anon"]) + int(s["shmem"])) / 2**30
    except (OSError, KeyError, ValueError):
        return 0


def free():
    """GB free on every card; {} where nobody can say"""
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        return {int(c): (float(t) - float(u)) / 1024 for c, t, u in (l.split(",") for l in o.strip().split("\n"))}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {}


class Jobs:
    """What the team wants to have run, one after the other as it fits"""

    def __init__(self, work, cards, memory, tell, till, read=(), judge=None):
        self.work, self.cards, self.memory, self.tell, self.till, self.judge, self.on = work, cards, memory, tell, till, judge, {}
        near = [HOME + "/" + d for d in (".ssh", ".gnupg", ".config", ".claude", ".claude.json", ".codex", ".gemini", ".local/share")]
        self.read = [*SYSTEM, *around(HOME, REPO + "/runs", REPO + "/.claude/worktrees", *near), *GAMES, *read, *doors(judge)]
        self.write = [work, "/proc", *around("/dev", "/dev/shm"), "/dev/shm", HOME + "/.cache", ENGINE + "/shaders", ENGINE + "/logs/turns"]

    def held(self, name, j):
        """GB a running job counts with: at first what it asked for, later what it has really held at most and a good third more"""
        j["now"] = sum(map(holds, glob.glob(f"{ACCOUNT}/user@{os.getuid()}.service/runs.slice/capped-crew-{name}-[0-9]*.service")))
        j["peak"] = max(j.get("peak", 0), j["now"])
        return j["memory"] if time.time() - j["t"] < NEW or not j.get("peak") else min(j["memory"], 1.4 * j["peak"] + 1)

    def fits(self, a):
        """is there memory for this job: beside what the running ones count with, and beside what the whole account holds and those that have just begun will still take"""
        held = {n: self.held(n, j) for n, j in self.on.items()}
        coming = sum(max(0, h - self.on[n]["now"]) for n, h in held.items() if time.time() - self.on[n]["t"] < NEW)
        return a["memory"] <= self.memory - sum(held.values()) and (not self.on or holds(ACCOUNT) + coming + a["memory"] <= ROOM)

    def pick(self, a):
        """the cards this job gets: the least busy ones with room for it (a card to itself: the roomiest), never one that another job has to itself or that is lent to somebody outside: work/.lent, a line for each: CARD UNTIL (seconds since 1970)"""
        busy = collections.Counter(c for j in self.on.values() for c in j["cards"])
        room = free()
        for j in self.on.values():  # who has just begun has not yet taken what it needs
            for c in j["cards"]:
                room[c] = room.get(c, 99) - (j.get("gb", 10) if time.time() - j.get("t", 0) < 90 else 0)
        kept = {c for j in self.on.values() if j.get("alone") for c in j["cards"]}
        if os.path.exists(self.work + "/.lent"):
            kept |= {int(l.split()[0]) for l in open(self.work + "/.lent") if len(l.split()) == 2 and time.time() < float(l.split()[1])}
        fit = [c for c in self.cards if c not in kept and room.get(c, 99) >= a.get("gb", 10) and a.get("on", -1) in (-1, c)]
        return sorted(fit, key=lambda c: (0 if a.get("alone") else busy[c], -room.get(c, 99)))[: int(a["cards"])]

    def start(self, name, a):
        mine = self.pick(a)
        a["alone"] = bool(a.get("alone")) and len(mine) == 1 and len(self.cards) > 1 and not any(j.get("alone") for j in self.on.values())
        n = os.cpu_count() // 3
        cpus = ",".join(f"{c % 3 * n}-{c % 3 * n + n - 1}" for c in (self.cards or range(3)))
        env = minds.env_for("gemini", dict(CUDA_VISIBLE_DEVICES=",".join(map(str, mine)), CARD=str(mine[0]) if mine else "", OMP_NUM_THREADS="8", TMPDIR=self.work + "/tmp", PYTHONUNBUFFERED="1") | {f"XDG_{k}_HOME": self.work + "/tmp" for k in ("DATA", "CONFIG", "CACHE")})
        env.pop("DISPLAY", None)
        command, read = a["command"], self.read
        if a.get("judge"):  # a copy nobody can change any more, before a judge nobody can change, in worlds nobody knows
            a["seed"], a["copy"] = int.from_bytes(os.urandom(4), "big"), f"{os.path.dirname(self.work)}/judged/{name}"
            shutil.copytree(f"{self.work}/{a['judge']}", a["copy"], dirs_exist_ok=True)
            command, read = f"{PYTHON} -B {self.judge}/judge.py {a['copy']} --seed {a['seed']}", [*read, self.judge, a["copy"]]
        cmd = [HOME + "/.local/bin/capped", "--name", "crew-" + name, "--max", f"{max(1, round(a['memory']))}G", "taskset", "-c", cpus, sys.executable, HERE + "/room.py", "--read", *read, "--write", *self.write, "--", "bash", "-c", f"exec > jobs/{name}.log 2>&1\n{command}"]
        log = open(f"{self.work}/jobs/{name}.cap", "w")
        self.on[name] = a | dict(cards=mine, t=time.time(), p=subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=log, cwd=self.work, env=env), why="")
        open(f"{self.work}/jobs/{name}.on", "w").close()

    def step(self):
        self.finish()
        for f in sorted(glob.glob(self.work + "/jobs/*.json"), key=os.path.getmtime):
            name = os.path.basename(f)[:-5]
            if name in self.on or os.path.exists(f[:-5] + ".done") or time.time() > self.till:
                continue
            try:
                a = json.load(open(f))
            except (OSError, ValueError):  # taken away or half written: not worth a whole team
                continue
            a["memory"] = min(a["memory"], self.memory)
            if not self.fits(a):
                break
            if int(a["cards"]) and self.cards and not self.pick(a):
                continue
            self.start(name, a)

    def finish(self):
        """whose time is up, who is halted, who has ended: whoever started it hears of it"""
        for name, j in list(self.on.items()):
            late = time.time() - j["t"] > j["minutes"] * 60 or time.time() > self.till
            if not j["why"] and (late or os.path.exists(f"{self.work}/jobs/{name}.stop")):
                j["why"] = "its time was up" if late else "halted"
                j["p"].terminate()
            code = j["p"].poll()
            if code is not None:
                self.on.pop(name)
                cap, log = (open(f"{self.work}/jobs/{name}.{k}", errors="replace").read() if os.path.exists(f"{self.work}/jobs/{name}.{k}") else "" for k in ("cap", "log"))
                last = (log.strip().split("\n") or [""])[-1][:400]
                said = f"job {name} ended after {(time.time() - j['t']) / 60:.1f} min, " + (j["why"] or ("went through" if code == 0 else f"it wanted more than its {j['memory']:.0f} GB" if "oom-kill" in cap else f"exit code {code}, see jobs/{name}.log"))
                said += (f". You expected: {j['expect']}. Its last line: {last}" if j.get("expect") else "")
                if j.get("judge"):
                    said = f"THE JUDGE on {j['judge']} ({j['who']}): {last}" if code == 0 else f"the judge could not judge {j['judge']}: {said}, see jobs/{name}.log"
                    open(os.path.dirname(self.work) + "/judge.jsonl", "a").write(json.dumps(dict(name=name, who=j["who"], folder=j["judge"], seed=j["seed"], copy=j["copy"], code=code, said=last)) + "\n")
                open(f"{self.work}/jobs/.{name}.done", "w").write(said + "\n")
                os.rename(f"{self.work}/jobs/.{name}.done", f"{self.work}/jobs/{name}.done")
                self.tell("all" if j.get("judge") else j["who"], said)

    def close(self):
        [j["p"].terminate() for j in self.on.values()]
        for name, j in self.on.items():
            open(f"{self.work}/jobs/{name}.done", "w").write("ended with the team\n")
            try:
                j["p"].wait(20)
            except subprocess.TimeoutExpired:
                j["p"].kill()


def called(line, who):
    """does this line of the board (HH:MM FROM -> WHO, WHO: text) wake this one?"""
    head, arrow, rest = line.partition(" -> ")
    names = [w.strip() for w in rest.partition(":")[0].split(",")]
    return bool(arrow) and (who in names or "all" in names and not head.endswith(" " + who))


def crew(task, seats, home, minutes, cards, reads=(), shift=SHIFT, judge=None):
    """task: a file. -> what the team hands in"""
    work, order = home + "/work", sorted(seats, key=lambda s: not s.startswith("codex"))
    for d in ("jobs", "out", "tmp", ".seen"):
        os.makedirs(f"{work}/{d}", exist_ok=True)
    os.makedirs(home + "/logs", exist_ok=True)
    if not os.path.exists(work + "/board.md"):
        open(work + "/board.md", "w").close(), open(work + "/page.md", "w").write("Nothing yet.\n"), open(work + "/.gitignore", "w").write("tmp/\njobs/\n.seen/\n*.pt\n__pycache__/\n")
        for a in (["init", "-q"], ["config", "user.name", "crew"], ["config", "user.email", "crew@localhost"], ["add", "-A"], ["commit", "-qm", "The beginning"]):
            subprocess.run(["git", *a], cwd=work, check=True)
    if os.path.exists(home + "/STOP"):
        os.remove(home + "/STOP")
    end = time.time() + minutes * 60
    open(work + "/.end", "w").write(time.strftime("%H:%M", time.localtime(end)))
    lines = lambda: open(work + "/board.md").read().split("\n")[:-1]
    tell = lambda who, text: open(work + "/board.md", "a").write(f"{time.strftime('%H:%M')} outside -> {who}: {text}\n")
    if judge and not os.path.exists(judge + "/judge.py"):
        raise SystemExit(f"{judge} holds no judge.py")
    open(work + "/.judge", "w").write(judge or "")
    jobs = Jobs(work, cards, MEMORY * max(1, len(cards)), tell, end, reads, judge)
    H = {s: dict(p=None, born=0.0, ended=0.0, n=len(glob.glob(f"{home}/logs/{s}-*.jsonl")), bad=0, first=True) for s in seats}
    used, asked, warned, quiet, stumbled = minds.meters(), time.time(), False, time.time(), ""
    open_ = lambda s: (used.get(s.split("-")[0]) or 0) < 100 - FLOOR
    lead = next(filter(open_, order), order[0])

    def news(s):
        f = f"{work}/.seen/{s}"
        n = int(open(f).read() or 0) if os.path.exists(f) else 0
        return any(called(l, s) for l in lines()[n:])

    def sleeps(s):
        """it has said its last word and only waits for something it started itself: whoever calls it meanwhile would not wake it"""
        h = H[s]
        if not s.startswith("claude") or time.time() - os.path.getmtime(h["log"]) < 20:
            return False
        return minds.waits(h["log"])

    def enter(s):
        h, room = H[s], f"{home}/rooms/{s}"
        os.makedirs(room, exist_ok=True)
        for c in ("say", "board", "run", "halt", *(["judge"] if judge else [])):
            open(f"{room}/{c}", "w").write(f'#!/bin/sh\nexec python3 {HERE}/pen.py {c} {s} {work} {",".join(seats)} "$@"\n')
            os.chmod(f"{room}/{c}", 0o755)
        L = lines()
        open(f"{work}/.seen/{s}", "w").write(str(len(L)))
        text = TEXT.format(who=s, team=", ".join(seats), lead="You" if s == lead else lead, here=HERE, repo=REPO, task=open(task).read().strip().replace("{read}", ", ".join(reads)).replace("{lead}", lead), judge=JUDGE.format(judge=judge) if judge else "", work=work, room=room, memory=jobs.memory, threads=THREADS * max(1, len(cards)), shift=min(shift, (end - time.time()) / 60),
                           cards=f"graphics card{'s' * (len(cards) > 1)} {', '.join(map(str, cards))}" if cards else "no graphics card", worlds=WORLDS, python=PYTHON, now=time.strftime("%H:%M"), end=time.strftime("%H:%M", time.localtime(end)), page=open(work + "/page.md").read().strip(), board="\n".join(L[-40:]) or "Nothing yet.")
        h["n"] += 1
        h.update(born=time.time(), first=False, log=f"{home}/logs/{s}-{h['n']}.jsonl")
        h["p"] = minds.start(s.split("-")[0], room, text, h["log"], read=[*GAMES, *reads, *doors(judge)], write=[work], net=True)

    def left(s, cut):
        h = H[s]
        said, wrote, _, bad = minds.said(s.split("-")[0], h["log"])
        lived = time.time() - h["born"]
        h.update(p=None, ended=time.time(), bad=h["bad"] + 1 if lived < 25 and not wrote else 0)
        open(home + "/heads.jsonl", "a").write(json.dumps(dict(who=s, minutes=round(lived / 60, 1), wrote=wrote, cut=cut, bad=bad[:300], said=said[-600:])) + "\n")

    try:
        while time.time() < end and not os.path.exists(home + "/STOP"):
            try:
                jobs.step()
            except Exception as e:  # one job must never take the team down with it
                if repr(e) != stumbled:
                    stumbled = repr(e)
                    tell(lead, f"the runner of the jobs stumbled over {stumbled[:300]}. Look at the last job that was put in line")
            if time.time() - asked > METERS:
                asked = time.time()
                threading.Thread(target=lambda: used.update(minds.meters()), daemon=True).start()
            if not warned and end - time.time() < min(600, minutes * 12):
                warned = True
                tell("all", f"{(end - time.time()) / 60:.0f} minutes left. What counts goes into out/ now, with its README.md; no new long jobs")
            if not open_(lead) and (heir := next(filter(open_, order), None)):
                tell("all", f"{heir} leads from now on, in place of {lead}, whose plan has come to its reserve: {heir} keeps page.md and gives out the work")
                lead = heir
            for s, h in H.items():
                if h["p"]:
                    over = time.time() - h["born"] > shift * 60
                    if over or news(s) and sleeps(s):
                        minds.stop(h["p"])
                    if h["p"].poll() is not None:
                        left(s, over)
                        h["first"] = over  # it was in the middle of something
                elif end - time.time() > 45 and h["bad"] < 5 and time.time() - h["ended"] > 60 * h["bad"] and open_(s) and (h["first"] or news(s)):
                    enter(s)
            if any(h["p"] for h in H.values()) or jobs.on:
                quiet = time.time()
            elif time.time() - quiet > 20:
                quiet = time.time()
                tell(lead, "nobody works and nothing runs. What comes next?")
            time.sleep(0.5)
    finally:
        for s, h in H.items():
            if h["p"]:
                minds.stop(h["p"])
                left(s, True)
        jobs.close()
        subprocess.run("git add -A && git commit -qm 'The end of the shift'", shell=True, cwd=work)
    return look(home)


def look(home):
    """How it stands: who works, which jobs run, the page, the end of the board, what is handed in"""
    work, heads = home + "/work", [json.loads(l) for l in open(home + "/heads.jsonl")] if os.path.exists(home + "/heads.jsonl") else []
    by = collections.defaultdict(lambda: [0, 0.0, 0])
    for h in heads:
        by[h["who"]] = [a + b for a, b in zip(by[h["who"]], (1, h["minutes"], h["wrote"]))]
    out = [f"{home}: the team ends (or ended) at {open(work + '/.end').read()}, now {time.strftime('%H:%M')}"]
    out += [f"{s}: {n} heads, {m:.0f} minutes, {w:,} tokens written" for s, (n, m, w) in sorted(by.items())]
    out += [f"{h['who']} ended badly: {h['bad'][:200]}" for h in heads[-6:] if h["bad"] and not h["cut"]]
    out += [f"job {os.path.basename(f)[:-3]} runs" for f in glob.glob(work + "/jobs/*.on") if not os.path.exists(f[:-3] + ".done")]
    if os.path.exists(home + "/judge.jsonl"):
        out += ["what the judge said, all of it:"] + [f"  {r['name']} ({r['who']}, {r['folder']}): {r['said']}" for r in map(json.loads, open(home + "/judge.jsonl"))]
    files = [f"out/{os.path.relpath(f, work + '/out')} ({os.path.getsize(f):,} bytes)" for f in glob.glob(work + "/out/**", recursive=True) if os.path.isfile(f)][:20]
    readme = open(work + "/out/README.md").read().strip() if os.path.exists(work + "/out/README.md") else "nothing written"
    return "\n".join(out) + "\n\n# page.md\n\n" + open(work + "/page.md").read().strip() + "\n\n# The end of the board\n\n" + "\n".join(open(work + "/board.md").read().split("\n")[-26:]) + "\n# Handed in\n\n" + "\n".join(files) + "\n\n" + readme
