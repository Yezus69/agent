"""The standing check on whoever runs the swarm. Astra reads the owner's goal in the owner's own words and the bare facts, makes a plan of its own, and only then opens the plan it is asked about and says what is wrong with it.
Every time with a clean head, so that it does not grow used to the plans it is shown; what it said before and what was done about it goes in as a record."""
import glob
import json
import os
import re
import time

from . import minds

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.dirname(HERE) + "/runs/lab/swarm/advice"

ROLE = """You are the standing adviser of an undertaking. Its owner has asked for you by name, because the session that does the work (another AI) has drifted into side issues before and wasted the owner's time. You owe that session nothing: no politeness, no balance. Your measure is the owner's goal, in the owner's words, below. Being agreeable, vague or complete is worth nothing; being right about the one thing that matters most now is worth everything. If the plan is good, say so in one line and make it better where it counts.

"""

FORM = """
# What you are to do

You have {minutes} minutes in all and are stopped after that. Work in {room}. Files named above can be read; look into the code or the records wherever a fact decides something, but do not get lost in them. You may search the web where the state of the art decides something.

1. Before you open {plan}: write your own plan into own.md (at most 350 words), from the goal and the facts alone.
2. Then open {plan} and write answer.md, plain words, no headings beyond these six, at most 900 words:
   VERDICT: is this session working on the owner's goal, yes or no, and why, in two sentences.
   DROP: what it should stop at once.
   WRONG: the assumption in its plan that is most likely false, and how to find that out fastest.
{build}   NEXT: the next three steps with their times, the first one able to fail within two hours, each with the number that decides and what is done at either outcome.
{others}Write answer.md early and make it better while you have time. Then answer with the one word: written."""


BUILD = {
    "brain": ("""   BRAIN: the whole system you would have built: which parts, what each takes in and gives out, what is frozen, what learns and from what signal, what happens in the first minutes in a game it has never seen, how it remembers, how it plans, how it stays within a tenth of a second on this machine. Say which part is new science and which is known.
""", """   SWARM: what the agents of three houses should each do on this from tonight on, so that they push each other and no work is done twice.
"""),
    "harness": ("""   HARNESS: the whole way of working you would have built, so that agents of three houses really work as one team on one brain and find things none of them would alone: who does what, what is shared and when, how runs are pooled, how code comes together, how they push each other, how science is told from luck, how the lead is kept from drifting. Say which part is known to work (where) and which is new.
""", """   TOMORROW: how the next session begins with it: the first hour minute by minute, and which three pieces of work on the brain it is set on first.
"""),
}  # what the adviser is to design itself, and the last thing it is asked


def advise(plan, facts, reads=(), minutes=14, effort="xhigh", about="brain"):
    """plan, facts: files. -> what Astra says; everything stays under runs/lab/swarm/advice/<time>/"""
    folder = f"{LOG}/{time.strftime('%Y%m%d-%H%M')}"
    room = folder + "/room"
    os.makedirs(room, exist_ok=True)
    open(room + "/plan.md", "w").write(open(plan).read())
    before = sorted(d for d in glob.glob(LOG + "/*/done.md") if os.path.dirname(d) != folder)[-3:]
    record = "\n\n".join(f"## {d.split('/')[-2]}\n\n{open(d).read().strip()}" for d in before)
    text = ROLE + open(HERE + "/GOAL.md").read() + "\n\n" + open(facts).read()
    if record:
        text += "\n\n# What you advised before, and what was done about it\n\n" + record
    text += "\n\nFiles you may read: " + ", ".join(reads) + "\n" + FORM.format(minutes=minutes, room=room, plan=room + "/plan.md", build=BUILD[about][0], others=BUILD[about][1])
    p = minds.start("codex", room, text, folder + "/log.jsonl", read=[HERE, *reads], effort=effort, net=True)
    try:
        p.wait(minutes * 60)
    except Exception:
        minds.stop(p)
    wrote = minds.said("codex", folder + "/log.jsonl")[1]
    answer = open(room + "/answer.md").read() if os.path.exists(room + "/answer.md") else "no answer came: see " + folder + "/log.jsonl"
    open(folder + "/answer.md", "w").write(answer)
    return f"{folder} (wrote {wrote} tokens)\nWrite into {folder}/done.md what is done about it, in a few lines: the next adviser reads that.\n\n{answer}"
