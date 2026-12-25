"""The judge of this problem: a whole agent plays real games it has never seen, alone and live. It is put down where somebody has just made a step forward in the game (a door, a leap, a foe, a thing to fetch),
and has a minute and a half to make the next one, as often as it likes to try. All these steps together are the whole game. The number: the share of steps it did not make, half of it those not made within 30 seconds. Beside it Super Mario 64 from its start.
python judge.py SOLUTION.py [open|whole|sealed|mario|black] [seconds of learning] [card] [seed]     whole: the same five games from beginning to end; sealed: five others that nobody has touched, whole; mario: only Super Mario 64, a quarter of an hour; black: open, with a black picture"""
import ast
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

HERE, HOME = os.path.dirname(os.path.abspath(__file__)), os.path.expanduser("~")
VENV, REPO = HOME + "/venvs/gpu", os.path.realpath(HERE + "/../../..")
DATA, LIVE = REPO + "/runs/lab/swarm/data/play", "/dev/shm/swarm/play"  # public/ is what agents may read
LESSONS = "/dev/shm/swarm/choose/public"
NOISE = 0.06  # two runs that differ by less than this say nothing
BODIES, MARIO, EACH, LIMIT, LONGEST = 7, 4, 7, 900, 520  # bodies in the unseen games, and in Super Mario 64; steps of each game; tenths of a second for a step; seconds for all of it: every body can fail five in a row by the clock
MINUTES, ALONE = 4.5, (8, 15)  # of Super Mario 64 beside the other games; bodies and minutes when there is nothing else
ROOM = {0: 24, 1: 24, 2: 72}
READ, TAKES, FINAL = [LESSONS], 210, "whole"  # what else agents may read; seconds a run takes as a rule; what the best are asked at the end
MADE = {"steps": 0.4}  # a step that is made in 90 s has at least half a mark
KINDS, UNIT, MOVES, LEARN = ("steps", "mario"), "share of steps made, half of it those made in 30 s", 40, 30  # for `swarm build`: the kinds of lives, what a gain is measured in, how many ways parts may bring, minutes a learning job may take
RACE, PAGE_MINUTES, FINALS, MOST = 3, 13, (101,), 2  # how many of the best are run anew between rounds; how long the page may take, so that these runs are in it


def says(code, name):
    """Whether the file sets this flag to True, however it is written (also REAL_TIME, BIG = True, True)"""
    try:
        for x in ast.parse(code).body:
            for t in x.targets if isinstance(x, ast.Assign) else ():
                pairs = zip(t.elts, x.value.elts) if isinstance(t, ast.Tuple) and isinstance(x.value, ast.Tuple) else [(t, x.value)]
                for a, v in pairs:
                    if isinstance(a, ast.Name) and a.id == name and isinstance(v, ast.Constant):
                        return v.value is True
    except SyntaxError:
        pass
    return False


def fits(solution, card):
    """Whether this agent can run on this card: one that says BIG = True needs the one with 72 GB"""
    return ROOM.get(card, 24) > 24 or not says(open(solution).read(), "BIG")


def questions(name, seed):
    """A first run is asked the same spots as every other; a run anew (seeds above 100) is asked others."""
    Q, out = json.load(open(f"{DATA}/private/{name}.json")), []
    for g in sorted({q["game"] for q in Q}):
        mine = [q for q in Q if q["game"] == g]
        lot = np.random.default_rng(7).permutation(len(mine))
        if seed >= 1000:  # a team that builds one brain: a quarter of the spots is never asked while it works (seeds from 2000 on ask them), the others one lot after the other
            apart = max(2, len(mine) // 4)
            pot = lot[-apart:] if seed >= 2000 else lot[:-apart]
            out += [mine[i] for i in np.roll(pot, -EACH * (seed % 1000))[:EACH]]
            continue
        out += [mine[i] for i in np.roll(lot, -EACH * (seed % 100 if seed > 100 else 0))[: EACH if name == "open" else 3]]
    return out


def stop(p, live):
    for pid in [p.pid] + ([json.load(open(live + "/seat"))] if os.path.exists(live + "/seat") else []):
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    p.wait(20)


def judge(solution, name="open", seconds=240, card=0, seed=0, log=None, on=None, looks=None):
    """on: {life: names of the parts that are switched on in it}, for a brain made of parts. looks: where the picture sheets go, if they are not for everybody"""
    code, t0, exam = open(solution).read(), time.time(), name.split("+")[0]
    Q = [] if exam == "mario" else questions("open" if exam == "black" else exam, seed)
    n, m, minutes = (0, *ALONE) if exam == "mario" else (BODIES, 0, 0) if exam in ("whole", "sealed") else (BODIES, MARIO, MINUTES)
    bad = [w for q in Q for w in (q["game"], q["game"].replace("_", " "), q.get("title") or q["game"]) if w.lower() in code.lower()]
    if bad:
        return dict(score=None, lines=[f"this file names a game ({bad[0]}): an agent has to do without knowing which game it is in"])
    if any(w in code for w in ("/proc", "cmdline", "INDUCTOR", "/compiled")):
        return dict(score=None, lines=["an agent does not look at what else runs on this machine, and leaves nothing behind but kept.pt and trace.pt"])
    room = os.path.dirname(os.path.abspath(solution))
    tag = "-".join(re.findall(r"tries/(\d+)(?:/([a-z]+-\d+))?", room)[0]).strip("-") if re.search(r"tries/\d+", room) else "-".join(re.findall(r"([\w-]+)/private/runs/(\d+)", room)[0]) if "/private/runs/" in room else os.path.basename(room)
    own, live = f"{LIVE}/own/{tag}-{time.time_ns()}", f"{LIVE}/live/{tag}-{time.time_ns()}"
    os.makedirs(own), os.makedirs(live, mode=0o700), os.makedirs(LIVE + "/compiled", exist_ok=True), os.makedirs(DATA + "/public/kept", exist_ok=True)
    shutil.copyfile(solution, own + "/solution.py")
    public, log, play = DATA + "/public", log or room + "/log.txt", LIVE + "/play"  # play/: all of public/ that an agent sees while it plays. The sheets in looks/ say what was to be done where
    os.makedirs(play, exist_ok=True)
    share = [f"{public}/{x}" for x in ("yard", "eyes.pt", "brain.pt", "minds", "kept")]
    for x in share:
        if not os.path.islink(f"{play}/{os.path.basename(x)}"):
            os.symlink(x, f"{play}/{os.path.basename(x)}")
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "USER")} | dict(
        HOME=HOME, TMPDIR=own, CUDA_VISIBLE_DEVICES=str(card), CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1", PLAY=play, LESSONS=LESSONS, YARD_RUNS=play,
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TORCHINDUCTOR_CACHE_DIR=LIVE + "/compiled", TRITON_HOME=LIVE + "/compiled", TORCHINDUCTOR_COMPILE_THREADS="1", TORCH_FR_BUFFER_SIZE="0", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    dev = [f"/dev/{d}" for d in os.listdir("/dev") if d.startswith("nvidia") or d in ("null", "zero", "urandom", "random", "full")]
    seat = [sys.executable, os.path.realpath(HERE + "/../../room.py"), "--read", VENV, HOME + "/.local/share/uv", HERE + "/seat.py", HERE + "/watch.py", os.path.realpath(HERE + "/../../room.py"), play, *share, LESSONS, HOME + "/models", HOME + "/.cache/huggingface", live + "/pictures", REPO + "/extern",
            "--write", own, LIVE + "/compiled", "/proc", *dev, "--", VENV + "/bin/python", "-B", "-u", HERE + "/seat.py", own + "/solution.py", str(n + m), str(seconds), str(seed), live + "/pictures"]  # fmt: skip
    looks = looks or f"{public}/looks/{tag}"
    open(live + "/pictures", "w").close()
    plan = dict(questions=Q, n=n, limit=LIMIT, longest=LONGEST, card=card, seed=seed, seconds=seconds, own=own, live=live, log=log, looks=looks, seat=seat, env=env, out=live + "/out.json", real=says(code, "REAL_TIME"), whole=exam in ("whole", "sealed"), patience=2400, mario=m, mario_ticks=int(minutes * 600), couch=REPO, black=exam == "black",
                code=json.load(open(DATA + "/private/where.json"))["code"], home=json.load(open(DATA + "/private/where.json"))["sealed" if exam == "sealed" else "home"])  # fmt: skip
    if on is not None:
        plan |= dict(on=on)
    if exam in ("whole", "sealed"):
        plan |= dict(limit=6000, longest=1900)
    if exam == "mario":
        plan |= dict(longest=1000)
    json.dump(plan, open(live + "/plan.json", "w"))
    p = subprocess.Popen([VENV + "/bin/python", "-B", "-u", HERE + "/world.py", live + "/plan.json"], stdout=open(live + "/world.log", "w"), stderr=subprocess.STDOUT, env=os.environ | dict(OMP_NUM_THREADS="2", CUDA_DEVICE_ORDER="PCI_BUS_ID"), start_new_session=True)
    try:
        p.wait(seconds + 300 + plan["longest"])
    except subprocess.TimeoutExpired:
        pass
    finally:
        stop(p, live)
    try:
        if not os.path.exists(plan["out"]):
            words = open(live + "/world.log", errors="replace").read().strip().splitlines()
            last = next((json.loads(l) for l in words[::-1] if l.startswith('{"broke"')), None)
            return dict(score=None, lines=[last["broke"], *last["tail"]] if last else ["the world broke, not your agent:", *[l[:200] for l in words[-6:]]])
        r = json.load(open(plan["out"]))
        if os.path.exists(live + "/kept.pt") and os.path.getsize(live + "/kept.pt") < 2 << 30:
            shutil.move(live + "/kept.pt", f"{public}/kept/{tag}.pt")
            r["kept"] = f"{public}/kept/{tag}.pt"
        if os.path.exists(own + "/trace.pt") and os.path.getsize(own + "/trace.pt") < 1 << 28:  # what it wrote down while it played: for whoever made it, never for another agent in play
            shutil.move(own + "/trace.pt", room + "/trace.pt")
        r["looks"] = looks
        r["asked"] = [(q["game"], q["k"]) for q in Q if [q["game"], q["k"]] not in [list(x) for x in r["none"]]]
        return dict(whole=whole, sealed=whole, mario=castle).get(exam, marks)(r, looks) | dict(took=r["ready"], raw=r)
    finally:
        shutil.copyfile(live + "/world.log", room + "/world.txt")
        shutil.rmtree(own, ignore_errors=True), shutil.rmtree(live, ignore_errors=True)


def marks(r, looks):
    """Every step that was asked counts, also one it had no time for; only one where the game itself went astray twice does not."""
    D, asked_ = r["got"], r["asked"]
    if len(asked_) < 0.6 * EACH * 5 or not D:
        return dict(score=None, lines=[f"the world broke, not your agent: only {len(asked_)} steps could be tested"])
    n, past, no = len(asked_), [d["first"] for d in D if d["first"] is not None], [d for d in D if d["first"] is None]
    by = {s: sum(f <= 10 * s for f in past) / n for s in (5, 10, 20, 30, 60, 90)}
    games = sorted({g for g, _ in asked_})
    first = {(d["game"], d["k"]): d["first"] for d in D}
    each = {g: [first.get((g, k)) is not None for h, k in asked_ if h == g] for g in games}
    M = r["mario"]
    past_, soon_ = float(np.mean([np.mean(v) for v in each.values()])), float(np.mean([np.mean([(first.get((g, k)) or 1e9) <= 300 for h, k in asked_ if h == g]) for g in games]))
    score = 1 - (past_ + soon_) / 2
    far, near = [d for d in no if d["there"] == 0], [d for d in no if d["there"] > 0]
    asked = [d for d in near if d["wants"] != "-"]
    lines = [
        f"missing {score:.4f}  (0: every step made within 30 s, 1: none). Unseen games: {len(past)} of {n} steps made alone in {LIMIT // 10} s, {sum(f <= 300 for f in past)} of them in 30 s",
        *([f"  SUPER MARIO 64 from the start of the game, {len(M)} bodies, {MINUTES} minutes: over the bridge {sum(x['bridge'] for x in M)}, in the castle {sum(x['castle'] for x in M)}, in a level {sum(x['level'] for x in M)}, stars {sum(x['stars'] for x in M)}"] if M else []),
        f"  pushed the stick and did not move from the spot: {sum(d['blind'] for d in D) / max(1, sum(d['ticks'] for d in D)):.0%} of the time" + (f", Mario {np.mean([x['blind'] for x in M]):.0%}, who died {sum(x['deaths'] for x in M)} times" if M else "")
        + f"; the stick jumped to quite another direction in {np.average([d['jumps'] for d in D], weights=[d['ticks'] for d in D]):.0%} of all tenths of a second" + (f", Mario {np.mean([x['jumps'] for x in M]):.0%}" if M else ""),
        "  steps made by " + ", ".join(f"{s} s {v:.2f}" for s, v in by.items()),
        f"  of the {len(no)} it did not make: {len(far)} times it never came within 3 body heights of the place; {len(near)} times it was there (for {np.median([d['there'] for d in near]) / 10 if near else 0:.0f} s) and it did not happen"
        + (f", {sum(d['did'] == 0 for d in asked)} of {len(asked)} times without once pressing the button wanted there" if asked else "") + f"; in {sum(d['part'] > 0 for d in no)} it did a part of it; it died in {sum(d['deaths'] > 0 for d in no)}" + (f"; {n - len(D)} it never came to" if n > len(D) else ""),
        "  by game: " + ", ".join(f"{g} {sum(v)}/{len(v)}" for g, v in each.items()),
        f"  {r['late']:.0%} of its answers came too late (over 100 ms for all {BODIES + MARIO} bodies), {r['slow']:.2f} beats a time; ready after {r['ready']} s, {r['whole']} s in all" + (f"; kept: {r['kept']}" if r.get("kept") else ""),
        f"  what it saw and pressed at every step it did not make: {looks}/*.jpg",
    ]  # fmt: skip
    short = f"{sum(f <= 300 for f in past)}/{len(past)} of {n} steps in 30/90 s" + (f"; Mario {sum(x['bridge'] for x in M)} bridge {sum(x['castle'] for x in M)} castle {sum(x['level'] for x in M)} level {sum(x['stars'] for x in M)} stars of {len(M)}" if M else "")
    return dict(score=score, lines=lines, share=1 - score, right=past_, short=short)


# ---- for `swarm build`: one brain made of parts, every life with other parts switched on


def units(seed):
    """The lives of the run with this seed"""
    return [f"{q['game']}:{q['k']}" for q in questions("open", seed)] + [f"mario:{i}" for i in range(MARIO)]


def pool(solution, on, seed, card, looks=None):
    """-> dict(rows: one for every life that was asked for, with its mark y from 0 to 1, cut: it was not lived to its end because the run was over; lines; broke: {part: why}; stopped; takes: {part: ms of a beat}; short)"""
    key = re.escape((re.match(r"KEY = '([^']*)'", open(solution).readline()) or ["", ""])[1])  # only lines with the key of this run come from the brain itself
    r = judge(solution, "open", 240, card, seed, on=on, looks=looks)
    room = os.path.dirname(os.path.abspath(solution))
    log = open(room + "/log.txt", errors="replace").read() if os.path.exists(room + "/log.txt") else ""
    out = dict(rows=[], lines=r["lines"], short=r.get("short", "broke"), broke=dict(re.findall(rf"^{key}PART (\S+) BROKE (.*)$", log, re.M)), stopped=re.findall(rf"^{key}PART (\S+) STOPS", log, re.M), takes={k: float(v) for k, v in re.findall(rf"^{key}PART (\S+) TAKES ([\d.]+) ms", log, re.M)})
    raw = r.get("raw")
    if not raw or r.get("score") is None:
        return out
    for d in raw["got"]:
        first = d["first"] or 1e9
        out["rows"].append(dict(cut=d["ended"] == "over" and d["first"] is None and d["ticks"] < 600, unit=f"{d['game']}:{d['k']}", kind="steps", y=0.5 * (first <= 900) + 0.5 * (first <= 300), film=f"{raw['looks']}/{d['game']}_{d['k']}.jpg") | {k: d.get(k) for k in ("first", "ticks", "why", "there", "closest", "wants", "did", "deaths", "part", "blind", "on")})
    lived = {r["unit"] for r in out["rows"]}
    out["rows"] += [dict(unit=u, kind="steps", y=0.0, cut=True, film="", first=None, ticks=0, why="", there=0, closest=0, wants="-", did=0, deaths=0, part=0, blind=0, on=None) for u in on if u not in lived and not u.startswith("mario:")]
    for i, x in enumerate(raw["mario"]):
        out["rows"].append(dict(unit=f"mario:{i}", kind="mario", y=0.2 * x["bridge"] + 0.3 * x["castle"] + 0.3 * x["level"] + 0.2 * (x["stars"] > 0), film=f"{raw['looks']}/mario_{i}_every_30_s.jpg") | {k: x.get(k) for k in ("bridge", "castle", "level", "stars", "deaths", "blind", "at", "on")})
    out["late"] = raw["late"]
    return out


def kind(unit):
    return "mario" if unit.startswith("mario:") else "steps"


def losses(rows, most=26):
    """Where the brain loses, over all lives: the steps it makes least, what was to be done there, and how it went"""
    by, M = {}, [r for r in rows if r["kind"] == "mario"]
    for r in rows:
        if r["kind"] == "steps":
            by.setdefault(r["unit"], []).append(r)
    if not by:
        return "no lives yet: look at the sheets in " + DATA + "/public/looks"
    lives = [r for v in by.values() for r in v]
    no = [r for r in lives if not r["first"]]
    far, idle = [r for r in no if not r["there"]], [r for r in no if r["there"] and r["wants"] != "-" and not r["did"]]
    out = [f"{len(lives)} lives at {len(by)} steps of five unseen games: {1 - len(no) / len(lives):.0%} made in 90 s, {np.mean([(r['first'] or 1e9) <= 300 for r in lives]):.0%} in 30 s.",
           f"Of the {len(no)} not made: {len(far) / max(1, len(no)):.0%} never came within 3 body heights of the place; the others stood there {np.median([r['there'] for r in no if r['there']] or [0]) / 10:.0f} s on the middle and it did not happen, {len(idle)} times without once pressing the button wanted there; {np.mean([r['deaths'] > 0 for r in no] or [0]):.0%} died on the way.",
           f"Super Mario 64, {len(M)} lives of {MINUTES} minutes: over the bridge {np.mean([r['bridge'] for r in M] or [0]):.0%}, in the castle {np.mean([r['castle'] for r in M] or [0]):.0%}, in a level {np.mean([r['level'] for r in M] or [0]):.0%}, a star {np.mean([(r['stars'] or 0) > 0 for r in M] or [0]):.0%}.", "", "MADE  | WHAT WAS TO BE DONE | HOW IT WENT WHERE IT WAS NOT MADE | FILM"]  # fmt: skip
    for u, v in sorted(by.items(), key=lambda x: (np.mean([r["y"] for r in x[1]]), -len(x[1])))[:most]:
        miss = [r for r in v if not r["first"]]
        if miss:
            out.append(f"{len(v) - len(miss)} of {len(v)} | {u}: {miss[-1]['why'] or 'come forward'} (button {miss[-1]['wants']}) | never near {sum(not r['there'] for r in miss)}, there {np.median([r['there'] for r in miss]) / 10:.0f} s, pressed it for {np.median([r['did'] or 0 for r in miss]) / 10:.1f} s, a part of it done in {sum(bool(r['part']) for r in miss)} | {miss[-1]['film']}")
    out += ["Super Mario 64 in pictures: " + " ".join(r["film"] for r in M[-4:])] if M else []
    return "\n".join(out)


def forbidden(code):
    Q = json.load(open(DATA + "/private/open.json")) + json.load(open(DATA + "/private/sealed.json"))
    bad = [w for q in Q for w in {q["game"], q["game"].replace("_", " "), q.get("title") or q["game"]} if w.lower() in code.lower()]
    return f"this file names a game ({bad[0]}): the brain has to do without knowing which game it is in" if bad else "the brain does not look at what else runs on this machine" if any(w in code for w in ("/proc", "cmdline", "INDUCTOR", "/compiled")) else ""


def fenced(command, own, extra=(), dev=(), env=None, seconds=None, log=None):
    """Somebody else's code, where it can read what it needs and write only into its own folder"""
    public = DATA + "/public"
    room = [sys.executable, os.path.realpath(HERE + "/../../room.py"), "--read", VENV, HOME + "/.local/share/uv", HERE, *[f"{public}/{x}" for x in ("yard", "eyes.pt", "brain.pt", "minds", "kept") if os.path.exists(f"{public}/{x}")], HOME + "/models", HOME + "/.cache/huggingface", REPO + "/extern", *extra, "--write", own, "/proc", *dev, *[f"/dev/{d}" for d in ("null", "zero", "urandom", "random", "full")], HOME + "/.cache/swarm-dry", "--", *command]
    return subprocess.Popen(room, stdin=subprocess.DEVNULL, stdout=log or subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=own, start_new_session=True,
        env={k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "USER")} | dict(HOME=HOME, TMPDIR=own, PLAY=public, LESSONS=LESSONS, YARD_RUNS=public, OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_DEVICE_ORDER="PCI_BUS_ID") | (env or {}))  # fmt: skip


def dry(code, others=(), core=False):
    """Whether a part runs at all, before a card is spent on it -> (yes or no, what there is to say)"""
    own = f"{LIVE}/own/dry-{time.time_ns()}"
    os.makedirs(own), os.makedirs(HOME + "/.cache/swarm-dry", exist_ok=True)
    try:
        files = [shutil.copyfile(code, own + ("/brain.py" if core else "/" + os.path.basename(code)))] + [shutil.copyfile(o, f"{own}/{os.path.basename(o).split('~')[0].removesuffix('.py')}.py") for o in others]
        p = fenced([VENV + "/bin/python", "-B", HERE + "/dry.py", *files], own, env=dict(CUDA_VISIBLE_DEVICES=""))
        try:
            said = p.communicate(timeout=200)[0]
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            return False, "it had not lived through 24 beats after 200 s"
        words = [l for l in said.splitlines() if l.strip() and "Loading" not in l]
        return p.returncode == 0, "\n".join(words[-12:])[-1800:]
    finally:
        shutil.rmtree(own, ignore_errors=True)


def learn(code, name, card):
    """A script that learns, on this card, beside the games. What it saves as out.pt is kept for the whole team -> (the end of its log, where the weights are)"""
    own, kept = f"{LIVE}/own/learn-{name}-{time.time_ns()}", f"{DATA}/public/kept/{name}.pt"
    os.makedirs(own)
    try:
        shutil.copyfile(code, own + "/learn.py")
        dev = [f"/dev/{d}" for d in os.listdir("/dev") if d.startswith("nvidia")]
        with open(own + "/log.txt", "w") as log:
            p = fenced([VENV + "/bin/python", "-B", "-u", own + "/learn.py"], own, extra=[LESSONS], dev=dev, env=dict(CUDA_VISIBLE_DEVICES=str(card), MINUTES=str(LEARN), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"), log=log)
            try:
                p.wait(LEARN * 60)
                end = f"ended with {p.returncode}"
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                end = f"stopped after {LEARN} minutes"
        there = os.path.exists(own + "/out.pt") and os.path.getsize(own + "/out.pt") < 4 << 30
        if there:
            shutil.move(own + "/out.pt", kept)
        return open(own + "/log.txt", errors="replace").read()[-3000:] + "\n" + end, kept if there else None
    finally:
        shutil.rmtree(own, ignore_errors=True)


def castle(r, looks):
    M, when = r["mario"], lambda k: " ".join(f"{x['at'][k]:.0f}" if x["at"][k] is not None else "-" for x in r["mario"])
    far = float(np.mean([0.15 * x["bridge"] + 0.15 * x["castle"] + 0.3 * x["level"] + 0.4 * (x["stars"] > 0) for x in M]))
    lines = [f"Super Mario 64 from the start of the game, {len(M)} bodies: over the bridge {sum(x['bridge'] for x in M)}, in the castle {sum(x['castle'] for x in M)}, in a level {sum(x['level'] for x in M)}, stars {sum(x['stars'] for x in M)}, died {sum(x['deaths'] for x in M)} times",
             f"  seconds until the castle: {when('castle')} | until a level: {when('world')} | until a star: {when('star')}", f"  pushed the stick and did not move: {np.mean([x['blind'] for x in M]):.0%} of the time; the stick jumped to quite another direction in {np.mean([x['jumps'] for x in M]):.0%} of all tenths of a second; every half minute in pictures: {looks}/mario_*.jpg"]  # fmt: skip
    return dict(score=1 - far, lines=lines, share=far)


def whole(r, looks):
    """A game it had no time to begin counts as one in which it came nowhere."""
    D, n = r["got"], len(r["asked"])
    each = {g: [d for d in D if d["game"] == g] for g in sorted({g for g, _ in r["asked"]})}
    far = float(np.mean([sum(d["progress"] for d in v) / sum(h == g for h, _ in r["asked"]) for g, v in each.items()]))
    lines = [f"whole games won {sum(d['won'] for d in D)} of {n}, how far on average {far:.3f}" + (f"; {n - len(D)} never begun" if n > len(D) else ""), "  by game: " + ", ".join(f"{g} " + " ".join(f"{d['progress']:.2f}{'!' if d['won'] else ''}" for d in v) for g, v in each.items())]
    return dict(score=1 - far, lines=lines, share=far, won=sum(d["won"] for d in D))


if __name__ == "__main__":
    a = sys.argv[1:] + ["open", "240", "0", "0"][len(sys.argv) - 2 :]
    r = judge(a[0], a[1], float(a[2]), int(a[3]), int(a[4]))
    print("\n".join(r["lines"]))
    if r.get("raw"):
        json.dump(r["raw"], open(os.path.splitext(a[0])[0] + f".{a[1]}{a[4]}.json", "w"))
