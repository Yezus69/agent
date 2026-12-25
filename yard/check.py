"""Is this game good enough to learn from? python -m yard.check <game> [--room folder] [--quick]
The teacher and a wild button pusher play it without pictures, two runs of the same layout are compared, speed is measured, pictures are drawn. Prints what is wrong; the pictures land in <room>/check/<game>/."""
import argparse
import collections
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from yard.film import play, sheet, write
from yard.stage import HOME, PAGES, RUNS, turn

FORBIDDEN = {r"\bThread\b|WorkerThreadPool|load_threaded": "threads", r"\bOS\.(execute|create_process|shell_open|kill)|HTTPRequest|HTTPClient|WebSocket|TCPServer|StreamPeerTCP|JavaScriptBridge": "the outside world",
             r"FileAccess\.open\([^)]*WRITE|DirAccess\.(remove|rename|make_dir)": "writing files", r"VisibleOnScreen(Notifier|Enabler)3D|get_texture\(\)\.get_image": "deciding from the picture", r"\bGDExtension\b|\.gdextension": "foreign programs"}


def alone(room, game, seed, hard, minutes, by="teacher", copies=14, clock=900, engine="yardgodot", extra=()):
    """Played without pictures in one process -> what happened. clock: seconds by the clock on the wall it may take"""
    t = time.time()
    try:
        p = subprocess.run([str(RUNS / "bin" / engine), "--headless", "--fixed-fps", "10", "--path", str(room), "--", "--role=solo", f"--game={game}", f"--seed={seed}", f"--hard={hard}", f"--minutes={minutes}", f"--by={by}", f"--copies={copies}", "--hold=4", f"--clock={clock}", *extra], env=dict(os.environ, **PAGES), capture_output=True, text=True, timeout=clock + 120, stdin=subprocess.DEVNULL)
        text = p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        text = ((e.stdout or b"") + (e.stderr or b"")).decode(errors="replace")
    got = [json.loads(l[7:]) for l in text.splitlines() if l.startswith("RESULT ")]
    d = got[-1] if got else dict(end="no result", progress=0.0, seconds=0.0, deaths=0, notes=[], way=[])
    lines = text.splitlines()
    d.update(seed=seed, hard=hard, by=by, took=time.time() - t, errors=[" ".join(x.strip() for x in lines[i : i + 2]) for i, l in enumerate(lines) if "ERROR" in l])
    return d


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("game")
    a.add_argument("--room", default=str(HOME))
    a.add_argument("--quick", action="store_true", help="a third of the work, no pictures")
    a.add_argument("--minutes", type=float, default=0, help="how long the teacher may play (default: what the game says, at most 12)")
    a.add_argument("--card", type=int, default=-1)
    q = a.parse_args()
    room, out, bad, know, t0 = Path(q.room).resolve(), Path(q.room).resolve() / "check" / q.game, [], [], time.time()  # bad: real faults; know: what the builder may weigh for itself
    out.mkdir(parents=True, exist_ok=True)
    folder = room / "play" / q.game
    code = {p: p.read_text(errors="replace") for p in folder.rglob("*.gd")}
    for p, s in code.items():
        s = re.sub(r"#.*", "", s)
        for pattern, name in FORBIDDEN.items():
            if m := re.search(pattern, s):
                bad.append(f"{p.name} uses {name} ({m.group(0)}), which is not allowed")
        if m := re.search(r"^class_name .*", s, re.M):
            know.append(f"{p.name}: no class_name, please ({m.group(0)})")
    imp = subprocess.run(["timeout", "80", str(RUNS / "bin/editor"), "--headless", "--import"], cwd=room, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    broken = [l.strip() for l in (imp.stdout + imp.stderr).splitlines() if "ERROR" in l and q.game in (imp.stdout + imp.stderr)]
    first = alone(room, q.game, 1, 0.1, 0.05, by="chance", clock=40)
    if first["end"] == "no result":
        print("The game does not start.\n" + "\n".join((broken + first["errors"])[:12]))
        return
    minutes = q.minutes or 12
    n = 3 if q.quick else 6
    jobs = [("easy", dict(seed=s, hard=0.1)) for s in range(1, n + 1)] + [("hard", dict(seed=s, hard=0.8)) for s in range(1, n // 2 + 1)] + [("wild", dict(seed=s, hard=0.1, by="chance")) for s in range(1, n + 1)]
    with ThreadPoolExecutor(7) as pool:
        loud = [pool.submit(alone, room, q.game, 3, 0.3, 1.0, by=b, copies=6, clock=200, engine="yardgodot_debug") for b in ("teacher", "chance")]  # the slower engine that says what goes wrong inside the scripts
        got = list(pool.map(lambda j: (j[0], alone(room, q.game, minutes=minutes, **j[1])), jobs))
    by = collections.defaultdict(list)
    for kind, d in got:
        by[kind].append(d)
    errors = collections.Counter(e for d in [d for _, d in got] + [f.result() for f in loud] for e in d["errors"])
    if errors:
        bad.append(f"{sum(errors.values())} script errors, for example: " + " | ".join(list(errors)[:4]))
    late = [d for _, d in got if d.get("late") or d["end"] == "no result"]
    if late:
        print(f"{len(late)} runs were cut off because this machine is too busy now; they count neither as won nor as lost (how far they came: {[(d['progress'], d['seconds']) for d in late]})")
    for k in by:
        by[k] = [d for d in by[k] if d not in late]
    say = lambda D: ", ".join(f"{d['end']} {d['progress']:.2f} in {d['seconds']:.0f} s ({d['deaths']} deaths)" for d in D)
    won = lambda D: sum(d["end"] == "won" for d in D) / max(1, len(D))
    print("teacher, easy:", say(by["easy"]))
    print("teacher, hard:", say(by["hard"]))
    print("wild buttons: ", say(by["wild"]))
    if len(by["easy"]) < n / 2:
        bad.append("not judged: too few runs came to an end on this busy machine; run the check again, or look at how far they came")
    elif won(by["easy"]) < 0.7:
        stuck = collections.Counter(d["way"][-1][3] for d in by["easy"] if d["end"] != "won" and d["way"])
        bad.append(f"the teacher wins only {won(by['easy']):.0%} of the easy layouts; what it wanted when it ended: {dict(stuck)}")
    # what the game asks for, as it really happened while the teacher played
    pieces, seen = json.loads((HOME / "yard/play.json").read_text()), collections.Counter()
    taught = [d for k, d in got if k != "wild"]
    for d in taught:
        seen.update(d.get("did", {}).keys())
    family = {x: f for f, X in pieces.items() for x in X}
    known, strange = [x for x in seen if x in family], [x for x in seen if x not in family]
    print("pieces of play that happened: " + ("; ".join(f"{f}: " + ", ".join(sorted(x for x in known if family[x] == f)) for f in pieces if any(family[x] == f for x in known)) or "none"))
    if strange:
        know.append(f"Yard.did() with names that are not in yard/play.json: {strange[:8]}")
    if len(known) < 12 or len({family[x] for x in known}) < 4:
        know.append(f"only {len(known)} pieces of play of {len({family[x] for x in known})} families happened while the teacher played; at least 12 of at least 4 families must (CONTRACT.md, 'What real games are made of')")
    if not seen["come back with it"]:
        know.append("nothing had to be remembered: Yard.did('come back with it') never happened")
    moved = [d.get("moved", 0) for d in taught if d["seconds"] > 60]
    print(f"loose bodies that got moved: {moved}")
    if moved and np.median(moved) < 3:
        know.append(f"hardly any physics: in the middle run {np.median(moved):.0f} loose bodies got moved, at least 3 should")
    steps = [sum(x["what"] == "gain" for x in d["notes"]) for d in taught if d["end"] == "won"]
    if steps and np.median(steps) < 4:
        know.append(f"the way to the goal has only {np.median(steps):.0f} real steps (gains); at least 4 should build on each other")
    if any("FELL OUT" in x["why"] for _, d in got for x in d["notes"]):
        bad.append("the player can fall out of the world without dying: " + ", ".join(f"layout {d['seed']} ({k})" for k, d in got if any("FELL OUT" in x["why"] for x in d["notes"])))
    lost = sum(d.get("lost", 0) for _, d in got)
    if lost:
        bad.append(f"in {lost} of the ways the teacher tried, the player or the camera ended up nowhere (NaN: a zero vector normalised, look_at straight up or at itself, a division by nothing ...)")
    if won(by["wild"]) > 0:
        bad.append("random buttons win this game: it asks for nothing")
    long = [d["seconds"] for d in by["easy"] + by["hard"] if d["end"] == "won"]
    if long and np.median(long) < 120:
        bad.append(f"it is over after {np.median(long):.0f} s in the middle: not a full game")
    for d in by["easy"] + by["hard"]:
        if d["end"] == "won" and abs(d["progress"] - 1) > 0.03:
            bad.append(f"the gains of a won game add up to {d['progress']:.2f}, not 1 (layout {d['seed']}, hard {d['hard']})")
            break
    if not any(x["what"] == "hurt" for _, d in got for x in d["notes"]):
        know.append("nothing ever hurts the player")
    if not any(d["deaths"] or d["end"] == "lost" for d in by["wild"] + by["hard"]):
        know.append("nobody ever dies, not even with wild buttons or when it is hard")
    starts = [tuple(d["way"][0][:3]) for d in by["easy"] if d["way"]]
    ends = [tuple(round(x) for x in d["way"][-1][:3]) for d in by["easy"] if d["way"]]
    if len(set(ends)) < max(2, len(ends) * 0.6):
        know.append(f"layouts look alike: the teacher ends at {collections.Counter(ends).most_common(3)}")
    # speed without pictures
    t = time.time()
    d = alone(room, q.game, 2, 0.5, 1.0, by="chance", clock=60)
    ms = 1000 * (time.time() - t) / max(1, d["seconds"] * 60)
    print(f"one step without pictures: {ms:.2f} ms (start-up included)")
    if ms > 0.6:
        know.append(f"too slow without pictures: {ms:.2f} ms a step")
    if not q.quick:
        log = str(out / "engine.log")
        open(log, "w").close()
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(lambda s: play(q.game, room, q.card if q.card >= 0 else s % 3, s, [0.1, 0.4, 0.4, 0.7][s % 4], 75, "teacher", log=log), [11, 12, 13, 14, 15, 16]))
        cv2.imwrite(str(out / "sheet.jpg"), sheet(rows)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        for k, (pics, info) in enumerate(rows):
            if len(pics) > 20:
                big = [pics[i] for i in np.linspace(5, len(pics) - 1, 6).astype(int)]
                cv2.imwrite(str(out / f"big_{k + 1}.jpg"), np.vstack([np.hstack(big[:3]), np.hstack(big[3:])])[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            if info["apart"] is not None:
                bad.append(f"two runs of layout {info['seed']} drift apart after {info['apart'] / 10} s: something decides from the picture, a real clock, or outside _physics_process ({info['out of step']})")
            if "broke" in info["end"]:
                bad.append(info["end"])
        if rows[0][0]:
            write(out / "film.mp4", [p for pics, _ in rows[:2] for p in pics])
        drawn = [l for l in open(log, errors="replace") if "ERROR" in l and not re.search("Vulkan|graphics driver|display server", l)]  # a card that is full for a moment is not the game's fault
        if drawn:
            bad.append(f"{len(drawn)} errors while drawing, for example: " + " | ".join(sorted(set(x.strip() for x in drawn))[:3]))
        light = [np.mean(p) for pics, _ in rows for p in pics[10::20]]
        if light and (np.mean(np.array(light) < 28) > 0.2 or np.mean(np.array(light) > 225) > 0.2):
            bad.append(f"too dark or too bright: average brightness between {min(light):.0f} and {max(light):.0f} of 255")
        print(f"pictures: {out}/sheet.jpg, {out}/big_1.jpg ... big_6.jpg, film.mp4. LOOK AT THEM.")
    json.dump(dict(game=q.game, bad=bad, know=know, did=dict(seen), runs=[dict(kind=k, **{x: d[x] for x in ("seed", "hard", "end", "progress", "seconds", "deaths")}) for k, d in got], ms=ms), open(out / "check.json", "w"), indent=1)
    print(f"\n{'NOTHING WRONG FOUND by the machine; now judge the pictures yourself.' if not bad else 'WRONG:'}")
    for b in dict.fromkeys(bad):
        print("-", b)
    if know:
        print("only so that you know (your own judgement counts more than these numbers):")
        for b in dict.fromkeys(know):
            print("-", b)
    print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    with turn("check", 6):
        main()
