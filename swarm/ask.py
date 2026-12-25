"""One question to many agents of the three houses, everybody alone in a room of their own. For the two first steps of research: everybody designs before anybody has seen another
design, and then every design goes without its author's name to two opponents from other houses."""
import glob
import os
import re
import time

from . import minds
from .crew import PYTHON, WORLDS
from .minds import REPO
from .team import HERE

SEALED = HERE + "/CANDIDATE.md"  # the best guess of an earlier session: who has read it no longer thinks alone

ALONE = """You are asked alone. Others get the same question, and nobody sees another answer before all are in. So do not write what everybody would write: say what you really hold to be true, and what would prove you wrong.

What it is all for, in the owner's own words: {here}/GOAL.md. What has been measured: {here}/FACTS.md. What has failed: {repo}/docs/FAILED.md and {repo}/docs/FAILED_SINCE_1217.md. Our own games: {worlds}/games, the newest code of the brain: {worlds}/yard. Read before you answer, and look into the code and the records wherever a fact decides something.{more}
Do not only think: try it. The three graphics cards are there for small experiments of a minute or two (CUDA_VISIBLE_DEVICES=0, 1 or 2; {python}; not more than 8 GB of a card, others are on them too). What was tried in the smallest world that could prove it wrong counts for more than what sounds good. Leave the script and what came out in your room, and say in your answer what you measured and what you only believe.

Change nothing outside your room {room}. Never send anything about this project or its owner to any site. Nobody will answer you.

You have {minutes:.0f} minutes in all and are stopped after that. Your answer is the file {room}/answer.md: write it early and make it better; what is not in it does not count.

# The question

{question}"""


def others(seats, back):
    """back: whose answers are handed on. -> {seat: the two or more it gets}, always from other houses, as evenly as it goes"""
    load = {s: [] for s in seats}
    for b in back:
        for _ in range(2):
            free = [s for s in seats if s.split("-")[0] != b.split("-")[0] and b not in load[s]]
            if free:
                taken = [s.split("-")[0] for s in seats if b in load[s]]
                load[min(free, key=lambda s: (s.split("-")[0] in taken, len(load[s]), seats.index(s)))].append(b)
    return load


def ask(question, seats, home, minutes=30, reads=(), of=None):
    """question: a file; of: the folder of an earlier ask, whose answers go to opponents. -> one page with everything that was said"""
    back = {os.path.basename(os.path.dirname(f)): open(f).read() for f in sorted(glob.glob(f"{of}/*/answer.md"))} if of else {}
    if of and os.path.exists(SEALED) and os.path.realpath(question) == HERE + "/ATTACK.md":  # the guess that was locked away has to stand up to the same opponents
        guess = open(SEALED).read()
        back["guess"] = guess[max(0, guess.find("**The claim.**")) :]
    gets, names, P = others(seats, back) if of else {}, {b: f"DESIGN_{chr(65 + i)}" for i, b in enumerate(back)}, {}
    asked, _, starts = open(question).read().partition("\n# Starting points\n")  # nine heads of the same kind asked the same thing think of the same thing: each begins somewhere else
    starts = [l[2:] for l in starts.split("\n") if l.startswith("- ")]
    for i, s in enumerate(seats):
        if of and not gets[s]:
            continue
        room = f"{home}/{s}"
        os.makedirs(room, exist_ok=True)
        for b in gets.get(s, []):
            open(f"{room}/{names[b]}.md", "w").write(back[b])
        more = "\nIn your room lie, without their authors' names: " + ", ".join(names[b] + ".md" for b in gets[s]) + ". Your answer names them by these letters.\n" if of else ""
        text = ALONE.format(here=HERE, repo=REPO, worlds=WORLDS, python=PYTHON, room=room, minutes=minutes, more=more, question=asked.strip() + (f"\n\n**Where you begin.** Each of the others begins somewhere else. You may end anywhere.\n{starts[i % len(starts)]}" if starts else ""))
        P[s] = minds.start(s.split("-")[0], room, text, f"{home}/{s}.jsonl", read=[WORLDS, *reads], hide=(SEALED,), net=True)  # the repository can be read anyway; naming this folder here would open what is sealed
    t = time.time()
    while time.time() - t < minutes * 60 and any(p.poll() is None for p in P.values()):
        time.sleep(1)
    [minds.stop(p) for p in P.values()]
    said = {s: open(f"{home}/{s}/answer.md").read().strip() if os.path.exists(f"{home}/{s}/answer.md") else "" for s in P}
    page = [f"# {len(P)} asked, {sum(map(bool, said.values()))} answered"]
    page += [f"{names[b]} is {'the last guess (swarm/CANDIDATE.md)' if b == 'guess' else f'by {b} ({of}/{b}/answer.md)'}; its opponents: {', '.join(s for s in P if b in gets[s])}" for b in back]
    page += [f"\n# {s}\n\n" + (re.sub(r"(?m)^#", "##", said[s]) or f"no answer: see {home}/{s}.jsonl") for s in P]
    open(home + "/page.md", "w").write("\n".join(page) + "\n")
    return f"{home}/page.md\n\n" + "\n".join(page)
