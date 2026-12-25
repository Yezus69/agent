"""All arms of the cold exam in SM64, one run at a time on each card, in the agreed order; then the counts.
python -m yard.exam_all OUT eyes.pt random.pt [--cards 0,1,2] [--parts 6] [--arms own,through,black,black_through,random,once]"""
import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

RB = Path("/home/yezus/agent/runs/lab/steerable/20261221b")
HERE = Path(__file__).resolve().parents[1]
LEVELS = dict(castle=("exam6", 53000), battlefield=("exam9", 52000))
LIVE = ["--late", "--pace"]
ARMS = dict(time=LIVE, own=LIVE, through=[*LIVE, "--through"], black=["--late", "--black"], black_through=["--late", "--through", "--black"], random=["--late"], once=["--late", "--follow", "0"])  # the controls as late as the others, but not by the clock


def spots(level, k, parts):
    """The spots of one part, as (body, tick)."""
    return sorted((c["body"], c["tick"]) for c in [c for c in json.loads((RB / LEVELS[level][0] / "picked.json").read_text()) if c["kind"] == "hard"][k::parts])


def whole(to, level, k, parts):
    """A run counts only when every spot of its part was tried, once, from its true starting place, and no game broke down on the way."""
    f, log = to / "tries.json", to.with_name(to.name + ".log")
    if not (f.exists() and (to / "ended").exists()) or "restarting in place" in log.read_text():
        return False
    T = json.loads(f.read_text())
    return sorted((c["body"], c["tick"]) for c in T) == spots(level, k, parts) and all(c["drift"] < 1 for c in T)


def places(q, arm, level, k):
    return [q.out / arm / f"{level}_{k}{x}" for x in ("", "_again1", "_again2")]


def job(q, arm, level, k, card):
    cases, seed = LEVELS[level]
    (q.out / arm).mkdir(parents=True, exist_ok=True)
    if any(whole(to, level, k, q.parts) for to in places(q, arm, level, k)):  # played already: nobody looks twice
        return
    for to in places(q, arm, level, k):
        if to.exists():
            continue
        eyes = q.random if arm in ("time", "random") else q.eyes
        cmd = ["capped", "--max", "16G", sys.executable, str(HERE / "yard/exam_sm64.py"), str(to), "--cases", str(RB / cases), "--eyes", str(eyes), "--seed", str(seed), "--part", str(k), str(q.parts), "--device", f"cuda:{card}", "--gpus", str(card), "--film", str(q.film), *ARMS[arm]]
        log = to.with_name(to.name + ".log")
        with open(log, "w") as f:
            p = subprocess.Popen(cmd, cwd=RB / "code_13047dcf", env=dict(os.environ, PYTHONPATH=f"{RB / 'code_13047dcf'}:{HERE}"), stdout=f, stderr=subprocess.STDOUT, pass_fds=(q.lock.fileno(),))
            try:
                p.wait(1500)
            except subprocess.TimeoutExpired:
                p.terminate()
                p.wait(60)
        said = re.findall(r"round .*", log.read_text())
        good = whole(to, level, k, q.parts)
        print(time.strftime("%H:%M"), arm, level, k, "" if good else "NOT WHOLE", said[-1] if said else log.read_text()[-300:].replace("\n", " "), flush=True)
        if good:
            return


def counts(q, arm):
    res, clock = {}, []
    share = lambda x: round(100 * sum(a for a, _ in x) / max(1, sum(n for _, n in x)), 2) if x else None
    for level in LEVELS:
        T, slow, worst, took, missing, runs = [], [], [], [], [], []
        for k in range(q.parts):
            got = next((p for p in places(q, arm, level, k) if whole(p, level, k, q.parts)), None)
            if got is None:
                missing.append(k)
                continue
            runs.append(got.name)
            T += json.loads((got / "tries.json").read_text())
            t = got.with_name(got.name + ".log").read_text()
            for a, n, b in re.findall(r"clock missed on ([\d.]+)% of (\d+) ticks, at worst by (-?\d+) ms", t)[-1:]:
                slow.append((float(a) * int(n) / 100, int(n))), worst.append(int(b))
            took += [(int(a), int(b)) for a, b in re.findall(r"(\d+) ms a tick for \d+ bodies \(99%: (\d+)\)", t)[-1:]]
        clock += slow
        res[level] = dict(spots=len(T), reached=sum(c["hit"] for c in T), parts_missing=missing, missed_ticks_percent=share(slow), worst_part=max((round(100 * a / n, 2) for a, n in slow), default=None), worst_ms=max(worst, default=None), ms_a_tick=took, runs=runs)
    res["all"] = [sum(res[x]["reached"] for x in LEVELS), sum(res[x]["spots"] for x in LEVELS)]
    res["missed_ticks_percent"] = share(clock)  # over every tick of the arm: this one decides whether it was live
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("eyes", type=Path)
    p.add_argument("random", type=Path)
    p.add_argument("--cards", default="0,1,2")
    p.add_argument("--parts", type=int, default=6)
    p.add_argument("--film", type=int, default=2)
    p.add_argument("--arms", default="own,through,black,black_through")
    p.add_argument("--only", type=int, default=0, help="for a test: only so many parts of each level")
    q = p.parse_args()
    q.out, q.eyes, q.random = q.out.resolve(), q.eyes.resolve(), q.random.resolve()  # the runs work in another folder
    q.out.mkdir(parents=True, exist_ok=True)
    q.lock = open(q.out / "lock", "w")  # held by the runs as well, so nobody starts again beside a run that has outlived its launcher
    try:
        fcntl.flock(q.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("somebody is still playing into this folder")
    sha, note = lambda x: hashlib.sha256(x.read_bytes()).hexdigest(), q.out / "weights.txt"
    if note.exists() and sha(q.eyes) not in note.read_text():
        raise SystemExit("this folder holds the exam of other weights")
    for mine in ("sight.py", "pretrained.py"):  # the eyes must be read by the very code they learned with
        for theirs in q.eyes.parents[1].glob(f"code*/yard/{mine}"):
            if sha(theirs) != sha(HERE / "yard" / mine):
                raise SystemExit(f"{mine} is not what these eyes learned with: {theirs}")
    with open(note, "a") as f:
        f.write(f"{time.strftime('%F %T')} {q.eyes} sha256 {sha(q.eyes)}; sight.py {sha(HERE / 'yard/sight.py')[:16]}, exam_sm64.py {sha(HERE / 'yard/exam_sm64.py')[:16]}\n")
    todo, lock = [(a, l, k) for a in q.arms.split(",") for k in range(q.only or q.parts) for l in LEVELS], threading.Lock()
    todo.sort(key=lambda x: q.arms.split(",").index(x[0]))

    def work(card, wait):
        time.sleep(wait)
        while True:
            with lock:
                if not todo:
                    return
                j = todo.pop(0)
            job(q, *j, card)

    W = [threading.Thread(target=work, args=(int(c), 25 * i)) for i, c in enumerate(q.cards.split(","))]
    [w.start() for w in W], [w.join() for w in W]
    for a in q.arms.split(","):
        r = counts(q, a)
        (q.out / f"{a}.json").write_text(json.dumps(r, indent=1))
        print(a, json.dumps(r), flush=True)
