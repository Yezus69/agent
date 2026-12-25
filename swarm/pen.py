"""What an agent of a crew has in its room: ./say ./board ./run ./halt ./judge. They only write into the common folder; crew.py, outside, does what they ask for."""
import argparse
import json
import os
import re
import shlex
import sys
import time

what, me, work, team, a = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(","), sys.argv[5:]
BOARD, JOBS = work + "/board.md", work + "/jobs"


def new():
    """What has come onto the board since this agent last looked"""
    f = f"{work}/.seen/{me}"
    n, L = int(open(f).read() or 0) if os.path.exists(f) else 0, open(BOARD).read().split("\n")[:-1]
    open(f, "w").write(str(len(L)))
    return [l for l in L[n:] if f" {me} -> " not in l]


def tail(name, lines=30):
    f = f"{JOBS}/{name}.log"
    return "\n".join(open(f, errors="replace").read()[-6000:].split("\n")[-lines:]) if os.path.exists(f) else ""


def wait(name, stay):
    t, done = time.time(), f"{JOBS}/{name}.done"
    while stay and time.time() - t < 510 and not os.path.exists(done):
        time.sleep(0.3)
    print((tail(name) + "\n" + open(done).read()) if os.path.exists(done) else f"{name} goes on; output in jobs/{name}.log" + ("\n" + tail(name) if stay else ". You are woken when it ends"))


if what == "say":
    if len(a) < 2 or a[0] not in (*team, "all"):
        sys.exit(f'./say WHO "text": WHO is one of {", ".join(team)}, or all. Everybody can read it; whoever it is addressed to is woken by it')
    with open(BOARD, "a") as f:
        f.write(f"{time.strftime('%H:%M')} {me} -> {a[0]}: {' '.join(' '.join(a[1:]).split())}\n")
    print("\n".join(new()) or "It is on the board. Nothing new from the others.")
elif what == "board":
    print("\n".join(new()) or "Nothing new on the board.")
    for f in sorted(os.listdir(JOBS)):
        if f.endswith(".json") and not os.path.exists(f"{JOBS}/{f[:-5]}.done"):
            print("job", f[:-5], "runs" if os.path.exists(f"{JOBS}/{f[:-5]}.on") else "waits in line", open(f"{JOBS}/{f}").read())
    print("now", time.strftime("%H:%M:%S") + ",", "the team ends at", open(work + "/.end").read())
elif what == "halt":
    open(f"{JOBS}/{a[0]}.stop", "w").close()
elif what == "run":
    p = argparse.ArgumentParser(prog="./run")
    p.add_argument("--memory", default="12"), p.add_argument("--gb", type=float, default=10), p.add_argument("--minutes", type=float, default=20), p.add_argument("--cards", type=int, default=1), p.add_argument("--on", type=int, default=-1), p.add_argument("--alone", action="store_true"), p.add_argument("--wait", action="store_true"), p.add_argument("--expect", default="")
    p.add_argument("name"), p.add_argument("command", nargs=argparse.REMAINDER)
    p = p.parse_args(a)
    if not re.fullmatch(r"[\w.-]+", p.name) or not p.command or os.path.exists(f"{JOBS}/{p.name}.json"):
        sys.exit("./run [--memory 12] [--gb 10] [--minutes 20] [--cards 1] [--on CARD] [--alone] [--wait] --expect TEXT NAME COMMAND: every job needs a new name (letters, numbers, - and _) and a command")
    if p.cards and not p.expect.strip():
        sys.exit('What do you expect to come out? --expect "..." comes before NAME, a number where there is one; "it runs" if it is only a trial. Whoever knows beforehand what they expect notices when something new turns up')
    with open(f"{JOBS}/.{p.name}", "w") as f:
        json.dump(dict(who=me, command=p.command[0] if len(p.command) == 1 else shlex.join(p.command), memory=float(p.memory.upper().rstrip("GIB")), gb=p.gb, minutes=p.minutes, cards=p.cards, on=p.on, alone=p.alone, expect=" ".join(p.expect.split())), f)
    os.rename(f"{JOBS}/.{p.name}", f"{JOBS}/{p.name}.json")
    wait(p.name, p.wait)
elif what == "judge":
    if not a or not os.path.isdir(f"{work}/{a[0]}"):
        sys.exit("./judge FOLDER: a folder inside the common one that holds a brain the way the judge wants it")
    name = f"judge-{1 + sum(f.startswith('judge-') and f.endswith('.json') for f in os.listdir(JOBS))}"
    with open(f"{JOBS}/.{name}", "w") as f:
        json.dump(dict(who=me, judge=a[0].rstrip("/"), command="", memory=20, gb=8, minutes=40, cards=1), f)
    os.rename(f"{JOBS}/.{name}", f"{JOBS}/{name}.json")
    wait(name, True)
