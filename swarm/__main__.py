"""python -m swarm build PROBLEM --as NAME [--rounds 1 --minutes 50 --settle 30 --team claude:3,codex:3,gemini:3 --cards 0,1,2]   all agents as one team on one brain; the same NAME goes on where it stopped; --settle: minutes the cards test on after the agents have gone (--rounds 0: only that); --finals: how often each of the two brains plays for the last number (--rounds 0 --settle 0 --finals 6: only that)
python -m swarm climb PROBLEM [--rounds 3 --minutes 25 --seconds 75 --cards 0,1,2 --groups body,ground --name NAME]   a team on a problem a machine can mark
python -m swarm check CLAIM.md --read PATH...   three houses try to break a claim from the raw records; what one finds another must reproduce
python -m swarm new IDEA.md                     is it new? three houses look for the work that already did it; what one finds another must read
python -m swarm ask QUESTION.md [--minutes 30 --team claude:3,codex:3,gemini:3 --as NAME --read PATH...]   everybody answers alone, nobody sees another answer; --of NAME: the answers of that round go without their authors' names to two opponents each from other houses
python -m swarm crew TASK.md --as NAME --cards 0 [--minutes 120 --read PATH... --judge FOLDER]   a mixed team, one agent of each house for one card and all nine for three, builds and trains one thing of its own for hours, in one common folder, on its own cards
python -m swarm advise PLAN.md --facts FACTS.md [--read PATH...]   Astra holds a plan against the owner's goal (swarm/GOAL.md); before anything that takes longer than half an hour
python -m swarm status [NAME]    where it stands, in a few lines          python -m swarm stop [NAME]    everybody out at once, the record stays
python -m swarm report [NAME]    what came of it                          python -m swarm meters         how much of each plan's week is used"""
import argparse
import json
import os
import sys
import time

from . import minds
from . import build as one_team
from .advise import advise
from .ask import ask
from .check import check, new
from . import crew as crews
from .report import report, status
from .team import HERE, Team

RUNS = os.path.dirname(HERE) + "/runs/lab/swarm"


def folder(name):
    if name:
        return f"{RUNS}/{name}"
    return max((f"{RUNS}/{d}" for d in os.listdir(RUNS)), key=os.path.getmtime)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=["build", "crew", "ask", "climb", "check", "new", "advise", "status", "stop", "report", "meters"])
    a.add_argument("name", nargs="?")
    a.add_argument("--rounds", type=int, default=3), a.add_argument("--minutes", type=float, default=25), a.add_argument("--seconds", type=int, default=75)
    a.add_argument("--cards", default="0,1,2"), a.add_argument("--groups"), a.add_argument("--team"), a.add_argument("--settle", type=float, default=30), a.add_argument("--finals", type=int, default=3), a.add_argument("--as", dest="under"), a.add_argument("--floor", type=float, default=15)
    a.add_argument("--read", nargs="*", default=[]), a.add_argument("--of"), a.add_argument("--judge"), a.add_argument("--facts"), a.add_argument("--about", choices=["brain", "harness"], default="brain")
    a = a.parse_args()
    a.team = a.team or ("claude:1,codex:1,gemini:1" if a.what == "crew" and len(a.cards.split(",")) < 3 else "claude:3,codex:3,gemini:3")  # one of each house for one card, everybody for all three
    os.makedirs(RUNS, exist_ok=True)
    if a.what in ("check", "new"):
        home, text, minutes = f"{RUNS}/{a.under or time.strftime('%Y%m%d-%H%M-') + a.what}", open(a.name).read(), a.minutes if a.minutes != 25 else 12
        print(home, flush=True)
        print(check(text, [os.path.realpath(r) for r in a.read], home, minutes=minutes) if a.what == "check" else new(text, home, minutes=minutes))
    elif a.what == "ask":
        home = f"{RUNS}/{a.under or time.strftime('%Y%m%d-%H%M%S-') + 'ask'}"
        print(home, flush=True)
        print(ask(a.name, [f"{h}-{k + 1}" for h, n in (x.split(":") for x in a.team.split(",")) for k in range(int(n))], home, a.minutes if a.minutes != 25 else 30, [os.path.realpath(r) for r in a.read], a.of and (a.of if "/" in a.of else f"{RUNS}/{a.of}").rstrip("/")))
    elif a.what == "crew":
        home = f"{RUNS}/{a.under or time.strftime('%Y%m%d-%H%M%S-') + 'crew'}"
        print(home, flush=True)
        print(crews.crew(a.name, [f"{h}-{k + 1}" for h, n in (x.split(":") for x in a.team.split(",")) for k in range(int(n))], home, a.minutes if a.minutes != 25 else 120, [int(c) for c in a.cards.split(",") if c], [os.path.realpath(r) for r in a.read], judge=a.judge and os.path.realpath(a.judge)))
    elif a.what == "advise":
        print(advise(a.name, a.facts, [os.path.realpath(r) for r in a.read], a.minutes if a.minutes != 25 else 14, about=a.about))
    elif a.what == "meters":
        print({k: f"{v:.0f}% used" if v is not None else "not readable" for k, v in minds.meters().items()})
    elif a.what == "status":
        home = folder(a.name)
        print(crews.look(home) if os.path.exists(home + "/work/board.md") else one_team.look(home) if os.path.exists(home + "/open/record.jsonl") else status(home))
    elif a.what == "report":
        home = folder(a.name)
        print(crews.look(home) if os.path.exists(home + "/work/board.md") else one_team.report(home) if os.path.exists(home + "/open/record.jsonl") else report(home))
    elif a.what == "stop":
        open(folder(a.name) + "/STOP", "w").close()
    elif a.what == "build":
        home = f"{RUNS}/{a.under or time.strftime('%Y%m%d-%H%M-') + a.name}"
        os.makedirs(home, exist_ok=True)
        if os.path.exists(home + "/STOP"):
            os.remove(home + "/STOP")
        seats = [f"{h}-{k + 1}" for h, n in (x.split(":") for x in a.team.split(",")) for k in range(int(n))]
        print(home, flush=True)
        team = one_team.Build(home, a.name, seats, 0, a.minutes, [int(c) for c in a.cards.split(",")], a.floor, a.settle, a.finals)
        team.rounds = team.round + a.rounds
        team.work()
        print(one_team.report(home))
    else:
        groups = json.load(open(f"{HERE}/problems/{a.name}/team.json"))
        if a.groups:
            groups = {k: groups[k] for k in a.groups.split(",")}
        home = f"{RUNS}/{a.under or time.strftime('%Y%m%d-%H%M-') + a.name}"
        os.makedirs(home, exist_ok=True)
        if os.path.exists(home + "/STOP"):  # the same name again: it goes on after its last whole round
            os.remove(home + "/STOP")
        json.dump(dict(problem=a.name, groups=groups, rounds=a.rounds, minutes=a.minutes, seconds=a.seconds, cards=a.cards), open(home + "/set.json", "w"), indent=1)
        print(home, flush=True)
        Team(home, a.name, groups, a.rounds, a.minutes, a.seconds, [int(c) for c in a.cards.split(",")], a.floor).work()
        print(report(home))
