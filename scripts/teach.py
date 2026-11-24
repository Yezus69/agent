import argparse
import glob
import io
import json
import os
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import PLACES, SPAN, STICK, STRETCH, Net, Tape, read_window, stack_windows, unroll
from couch.agent.s2 import S2
from couch.configs import load

REPO = Path(__file__).resolve().parents[1]
BASE = ("You are an expert video-game analyst. You look carefully at every image you are given, frame by frame, and reason about what each "
        "one shows and how the frames connect in time before you answer. You answer with the requested JSON only.")
DEV = "Review the recording you are given and answer with the requested JSON. Do not run commands and do not read or write files."
SCHEMA = {"type": "object", "properties": {"rows": {"type": "array", "items": {"type": "object", "properties": {"row": {"type": "integer"}, "at": {"type": "integer"}, "place": {"type": "string"}, "next": {"type": "string"},
          "gain": {"type": "integer", "enum": [-2, -1, 0, 1, 2]}, "known": {"type": "boolean"}, "stick": {"type": "integer"}, "button": {"type": "string", "enum": ["none", "A", "B", "Z"]}},
          "required": ["row", "at", "place", "next", "gain", "known", "stick", "button"], "additionalProperties": False}}}, "required": ["rows"], "additionalProperties": False}
KNOW = {"type": "object", "properties": {"places": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "looks": {"type": "string"}, "do": {"type": "string"}}, "required": ["name", "looks", "do"],
        "additionalProperties": False}}, "not_the_way": {"type": "array", "items": {"type": "string"}}, "last_step": {"type": "string"}}, "required": ["places", "not_the_way", "last_step"], "additionalProperties": False}
NEXT = {"type": "object", "properties": {"taken": {"type": "string"}, "star": {"type": "string"}, "course": {"type": "string"}, "why": {"type": "string"}}, "required": ["taken", "star", "course", "why"], "additionalProperties": False}
AFTER = {"type": "object", "properties": {"moments": {"type": "array", "items": {"type": "object", "properties": {"moment": {"type": "integer"}, "reached": {"type": "string", "enum": ["yes", "no", "unclear"]},
         "after": {"type": "string"}}, "required": ["moment", "reached", "after"], "additionalProperties": False}}}, "required": ["moments"], "additionalProperties": False}
NOTES = {"type": "object", "properties": {"notes": {"type": "string"}}, "required": ["notes"], "additionalProperties": False}
LATER = (300, 600)
STEP, K, ROWS, PER, GROUP, BURN = 20, 4, 12, 3, 4, 448


def setting(context, goal):
    held = goal.get("held", [])
    return context + (f" The player holds {len(held)} star{'s' * (len(held) != 1)}: {'; '.join(held)}." if held else " The player holds no star yet.") + f" The player's goal now is the star \"{goal['star']}\"."


def brief(context, goal):
    return (setting(context, goal) + " You know this game well. Write what a coach who has finished it would tell a new player before this star. First the places on the way, in order, from where a "
            "life begins to the moment the star is taken: for each a short name, what it looks like on the screen so that it can be recognised in a single frame of the player's own play (looks), and what to do "
            "there with the controller to get to the next one, with what hurts or throws the player back (do). Leave no step out: a new player gets lost between any two places that are far apart, so "
            "name every stretch of ground, bridge, slope, turn and gate that is passed, and the stages of the last fight. Then the things that look like the way and are not, each with how to tell it "
            "from the way and where to go instead (not_the_way). Then exactly how the last step is done, button by button, and what undoes it (last_step). Be concrete and complete: this text will "
            "stand before every later question about the player's play. Answer with JSON {\"places\": [{\"name\": ..., \"looks\": ..., \"do\": ...}, ...], \"not_the_way\": [...], \"last_step\": ...}.")


def coach(know):
    if not know:
        return ""
    places = " ".join(f"{i + 1}. {p['name']}: {p['looks']} Do: {p['do']}" for i, p in enumerate(know["places"]))
    return (" What a coach who has finished this game says of the way to this star (the coach's knowledge of the game, not the player's own findings). The places on the way, in order: " + places +
            " Not the way: " + " ".join(know["not_the_way"]) + " The last step: " + know["last_step"])


def prompt(context, goal, rows, notes, know=None):
    known = f" Notes the player has kept from their own earlier play in this level (their own findings; judge with them in mind): {notes}" if notes else ""
    at = (f"the number of the place in the coach's list where the player is at the end of the stretch (at: 1 to {len(know['places'])}, or 0 when the player is at none of them); " if know else "0 (at); ")
    return (setting(context, goal) + coach(know) + f"{known} The images show {rows} short stretches of the player's own play at the game's full resolution, one per row, numbered at "
            f"the left; the numbering runs on from image to image. Each row is {K} frames in time order, one every {STEP / 10:g} seconds, oldest on the left; the rows are unrelated moments, often "
            f"of different lives. For every row say {at}where the player is at the end of the stretch in a few words (place); the nearest place or thing the player should get to next from there to "
            "make progress toward that star, in a few words (next); whether over the stretch the player got closer to that next place (gain): 2 clearly closer, 1 probably closer, 0 it cannot "
            "be told, -1 probably further away or probably wasted, -2 clearly further away or clearly wasted; and whether the notes above already settle what to head for from that place "
            "(known: true or false; false when there are no notes). Then say what to press at the END of the stretch, in the row's last frame, to head for that next place. The control stick "
            "moves Mario relative to the camera: pushed up it sends him away from the camera, up the screen; pushed left, to the left of the screen. Give the way to push it as an hour on a "
            "clock face laid on the screen around Mario: 12 is straight up the screen, 3 is to the right, 6 is toward the camera, 9 is to the left, any hour from 1 to 12, and 0 when the "
            "stick should be left alone at that moment (stick). Look at where the ground, the path or the bridge actually runs from Mario's feet in that last frame and give the hour that "
            "follows it; when the thing ahead will not give way, give the hour that leads away from it and round it. And the button to press at that moment, if any: A jumps, B punches "
            "or grabs, Z crouches, none (button). A stretch is wasted when the player gets nowhere in it and nothing he is doing could get him anywhere: he stands, or pushes "
            "against a thing that will not give way (a wall, a shut gate, bars, the side of a platform), or keeps repeating an act that is not working; say in the place what the thing is. "
            "Standing is not wasted where waiting is itself the way (a lift or platform about to arrive, a text or menu being read, a screen that must be passed). "
            "Judge by where Mario gets to over the stretch, not by the camera angle, his health or his lives. Where the coach's way and the player's notes disagree, "
            "the coach knows the game and the notes know what this player has managed so far: a way the coach names stays the way however often the player has failed on it, and getting further "
            "along it than before is closer; a way the coach calls wrong is not closer however far the player gets on it. Answer with JSON "
            "{\"rows\": [{\"row\": ..., \"at\": ..., \"place\": ..., \"next\": ..., \"gain\": ..., \"known\": ..., \"stick\": ..., \"button\": ...}, ...], one entry per row.")


def what_followed(context, goal, heads):
    said = " ".join(f"Moment {k + 1}: the player was at \"{place}\" and the next place to get to was judged to be \"{nxt}\"." for k, (place, nxt) in enumerate(heads))
    return (setting(context, goal) + f" The images show {len(heads)} moments of the player's own play at the game's full resolution, one image per moment, in order. "
            f"In each image the three rows are the SAME life: row a first, row b {LATER[0] // 10} seconds after row a, row c {LATER[1] // 10} seconds after row a (the labels at the left give the "
            f"moment's number and the row's letter). Each row is {K} frames in time order, one every {STEP / 10:g} seconds, oldest on the left. {said} For every moment say whether by rows b and c "
            "the player got to that next place (reached: yes, no or unclear) and what happened in rows b and c, in a few words (after). Answer with JSON "
            "{\"moments\": [{\"moment\": ..., \"reached\": ..., \"after\": ...}, ...], one entry per moment.")


def reflect(context, goal, records, know=None):
    lines = "\n".join(f"{i + 1}. at: {r['place']} | headed for: {r['next']} | got there: {r['reached']} | then: {r['after']}" for i, r in enumerate(records))
    return (setting(context, goal) + coach(know) + f" Below are {len(records)} records from the player's own earlier play: where the player was, what they should have headed for next "
            "as it looked then, whether they got there within a minute, and what happened. Write the notes a careful player would keep from these records to play better: which places lead on "
            "and which do not, which ways were tried and how often they worked, and where to head from each place. Give the counts the records show. Then use what the coach says of the game to "
            "tell two things apart, and say plainly which is which: a place on the coach's way where the player keeps failing because the play is not yet good enough (say that it is the way and "
            "must be kept at, and what to do differently there with the controller), and a way that looks right and is not (say that it never leads on, and where to head instead). Where the "
            "records show a thing working that the coach did not name, keep it. At most 1,500 characters. Answer with JSON {\"notes\": ...}.\n\n" + lines)


def what_next(context, goal):
    return (setting(context, goal) + " The player's star counter has just risen. The image shows that moment of the player's own play: four frames in time order, one every two seconds. Say which star the "
            "player has just taken, by the name the game gives it (taken; \"none\" when the frames do not show a star being taken). Then, counting that star as held, say which star the player "
            "should go for next (star, by the name the game gives it, and course): the one that asks the least new ground and the fewest new skills beyond what getting the held stars has already "
            "taught, and why. Answer with JSON {\"taken\": ..., \"star\": ..., \"course\": ..., \"why\": ...}.")


def sheet(stretches, first=1, labels=None):
    rows = []
    for n, fs in enumerate(stretches):
        tiles = [cv2.resize(np.ascontiguousarray(f), (320, 240), interpolation=cv2.INTER_NEAREST) for f in fs]
        row = np.concatenate(sum([[t, np.full((240, 6, 3), 255, np.uint8)] for t in tiles], [])[:-1], 1)
        tag = np.full((240, 56, 3), 0, np.uint8)
        text = labels[n] if labels else str(first + n)
        cv2.putText(tag, text, (4, 134), cv2.FONT_HERSHEY_SIMPLEX, 1.4 if len(text) < 2 else 0.9, (255, 255, 255), 3 if len(text) < 2 else 2, cv2.LINE_AA)
        rows.append(np.concatenate([tag, row], 1))
    gap = np.full((10, rows[0].shape[1], 3), 255, np.uint8)
    return np.concatenate(sum([[r, gap] for r in rows], [])[:-1], 0)


class Film:
    def __init__(self, run):
        self.dir = Path(run) / "archive"

    def last(self):
        files = sorted(self.dir.glob("a*.npz"))
        if not files:
            return -1
        with np.load(files[-1]) as z:
            return int(files[-1].stem[1:]) + (len(z["act"]) - 1) * int(z["stride"])

    def frames(self, body, ticks):
        out = {}
        for f in sorted(self.dir.glob("a*.npz")):
            t0 = int(f.stem[1:])
            if t0 > max(ticks) or t0 + 600 < min(ticks):
                continue
            with np.load(f) as z:
                n, stride, rows = int(z["n"]), int(z["stride"]), len(z["act"])
                for t in ticks:
                    r = (t - t0) // stride
                    if t0 <= t < t0 + rows * stride and (t - t0) % stride == 0:
                        out[t] = np.asarray(Image.open(io.BytesIO(z["jpg"][z["off"][r * n + body]:z["off"][r * n + body + 1]].tobytes())).convert("RGB"))
        return [out[t] for t in ticks] if len(out) == len(ticks) else None


def candidates(tp, last, since, rng, n):
    ready, out, seen = tp.ready(), [], set()
    lo = max(tp.oldest + BURN + 66, since)
    for _ in range(40 * n):
        if len(out) >= n:
            break
        b = int(rng.integers(tp.n))
        hi = min(int(ready[b]) - 2, last) - (STRETCH - 1)
        if hi <= lo:
            continue
        t = int(rng.integers(lo // STEP + 1, hi // STEP + 1)) * STEP
        rows = np.arange(t - SPAN + 1, t + STRETCH) % tp.c
        if (b, t) in seen or not (np.asarray(tp.lit[rows, b]).all() and np.asarray(tp.ok[rows, b]).all()) or np.asarray(tp.first[rows[1:], b]).any() or np.asarray(tp.cut[rows, b]).any():
            continue
        seen.add((b, t))
        out.append((b, t))
    return out


def whole(tp, b, t, last):
    rows = np.arange(t - SPAN + 1, t + STRETCH) % tp.c
    return (tp.oldest + BURN + 66 <= t <= min(int(tp.ready()[b]) - 2, last) - (STRETCH - 1) and np.asarray(tp.lit[rows, b]).all() and np.asarray(tp.ok[rows, b]).all()
            and not np.asarray(tp.first[rows[1:], b]).any() and not np.asarray(tp.cut[rows, b]).any())


def window(tp, b, t):
    return read_window(tp, b, t, STRETCH, BURN)


@torch.no_grad()
def states(net, wins, dev):
    out = []
    for i in range(0, len(wins), 8):
        bt = {k: torch.as_tensor(v).to(dev) for k, v in stack_windows([w() if callable(w) else w for w in wins[i:i + 8]]).items()}
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            h = unroll(net, bt).float()
        out.append(h[:, BURN:BURN + STRETCH:STEP].cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, K, net.d), np.float32)


def stored(store, cap, goal):
    for f in sorted(store.glob("*.npz"), key=lambda f: f.stat().st_mtime)[-cap:]:
        with np.load(f, allow_pickle=False) as z:
            if "goal" not in z.files or str(z["goal"]) == goal:
                win = {k: z[k] for k in z.files if k not in ("gain", "does", "at", "goal", "stick", "button")}
                yield f, win | {k: np.zeros(len(win["lit"]), np.float16) for k in ("far",) if k not in win}, float(z["gain"]), int(z["at"]) if "at" in z.files else -1, int(z["stick"]) if "stick" in z.files else -1


def places(h, at, alpha, least=8):
    out = np.zeros((PLACES, h.shape[1] + 1), np.float32)
    out[:, -1] = -1e4
    known = [k for k in range(PLACES) if (at == k).sum() >= least]
    if len(known) < 2:
        out[0, -1] = 0.0
        return out, known
    sd = h.std(0) + 1e-6
    hs = (h - h.mean(0)) / sd
    Y = np.stack([(at == k).astype(np.float64) for k in known], 1)
    W = np.linalg.solve(hs.T @ hs + alpha * np.eye(hs.shape[1]), hs.T @ (Y - Y.mean(0))) / sd[:, None]
    out[known, :-1], out[known, -1] = W.T, Y.mean(0) - h.mean(0) @ W
    return out, known


def hours(stick):
    c = np.arange(STICK)
    x, y = c % 5 - 2, c // 5 - 2
    rim = np.maximum(np.abs(x), np.abs(y)) == 2
    out = np.zeros((len(stick), STICK), np.float64)
    turn = np.radians(90.0 - 30.0 * stick)[:, None] - np.arctan2(y, x)[None, :]
    out[:, rim] = np.exp(12.0 * (np.cos(turn[:, rim]) - 1))
    out /= out.sum(1, keepdims=True)
    out[stick == 0] = np.eye(STICK)[STICK // 2]
    return out


def presses(h, stick, alpha, least=32):
    out = np.zeros((STICK, h.shape[1] + 1), np.float32)
    if len(stick) < least:
        return out
    sd = h.std(0) + 1e-6
    hs, Y = (h - h.mean(0)) / sd, hours(stick)
    W = np.linalg.solve(hs.T @ hs + alpha * np.eye(hs.shape[1]), hs.T @ (Y - Y.mean(0))) / sd[:, None]
    out[:, :-1], out[:, -1] = W.T, Y.mean(0) - h.mean(0) @ W
    return out


def line(hm, gain, alpha):
    pairs = [(a, b) for a in range(K) for b in range(a + 1, K)]
    X = np.concatenate([hm[:, b] - hm[:, a] for a, b in pairs])
    y = np.concatenate([gain / 2 * (b - a) / (K - 1) for a, b in pairs])
    sd = X.std(0) + 1e-6
    Xs = (X - X.mean(0)) / sd
    return (np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xs.shape[1]), Xs.T @ (y - y.mean())) / sd).astype(np.float32)


def refit(net, store, dev, alpha, cap, goal):
    files, hm, gain, part, at, stick = [], [], [], [], [], []
    for f, win, g, k, st in stored(store, cap, goal):
        files.append(f)
        gain.append(g)
        at.append(k)
        stick.append(st)
        part.append(win)
        if len(part) == 16:
            hm.append(states(net, part, dev))
            part = []
    hm += [states(net, part, dev)] if part else []
    if len(files) < 64:
        return (None, None, None), {"stretches": len(files)}
    hm, gain, at, stick = np.concatenate(hm), np.array(gain, np.float32), np.array(at), np.array(stick)
    fold = np.array([zlib.crc32("-".join(f.stem.split("-")[:-1]).encode()) % 4 for f in files])
    said, named, turned = np.zeros(len(gain), np.float32), np.full(len(gain), -1), np.full(len(gain), np.nan)
    shown = (stick >= 0) & (stick <= 12)
    for k in range(4):
        if ((fold != k) & shown).sum() >= 32 and (shown & (fold == k) & (stick > 0)).any():
            w = presses(hm[(fold != k) & shown, -1], stick[(fold != k) & shown], alpha / 3)
            m = shown & (fold == k) & (stick > 0)
            best = (hm[m, -1] @ w[:, :-1].T + w[:, -1]).argmax(1)
            off = np.degrees(np.arctan2(best // 5 - 2, best % 5 - 2)) - (90.0 - 30.0 * stick[m])
            turned[m] = np.where(best == STICK // 2, 180.0, np.abs((off + 180) % 360 - 180))
        if (fold == k).any() and (fold != k).sum() >= 48:
            said[fold == k] = (hm[fold == k, -1] - hm[fold == k, 0]) @ line(hm[fold != k], gain[fold != k], alpha)
            w, _ = places(hm[(fold != k) & (at >= 0), -1], at[(fold != k) & (at >= 0)], alpha / 3)
            named[fold == k] = (hm[fold == k, -1] @ w[:, :-1].T + w[:, -1]).argmax(1)
    sure, told = gain != 0, at >= 0
    where, known = places(hm[told, -1], at[told], alpha / 3)
    return (line(hm, gain, alpha), where, presses(hm[shown, -1], stick[shown], alpha / 3)), {"stretches": len(files), "pressed": int(shown.sum()),
                                            "bodies_held_out_press_within_30_deg": round(float((turned[np.isfinite(turned)] <= 30).mean()), 3) if np.isfinite(turned).any() else None,
                                            "bodies_held_out_press_median_deg": round(float(np.median(turned[np.isfinite(turned)])), 1) if np.isfinite(turned).any() else None, "bodies_held_out_agree": round(float((np.sign(said[sure]) == np.sign(gain[sure])).mean()), 3) if sure.any() else None,
                                            "bodies_held_out_abs_on_zero": round(float(np.abs(said[~sure]).mean()), 3) if (~sure).any() else None, "places_read": known,
                                            "bodies_held_out_place": round(float((named[told] == at[told]).mean()), 3) if told.any() else None,
                                            "bodies_held_out_false_high": round(float((named[told] >= at[told] + 2).mean()), 3) if told.any() else None}


def read_net(path, dev):
    s = torch.load(path, map_location="cpu", weights_only=False)
    net = Net(s["cfg"]["size"], s["cfg"]["ctx"], s["cfg"].get("button_floor", 0.01))
    net.load_state_dict(s["net"], strict=False)
    return net.to(dev).eval(), int(s["updates"])


def publish(way, path, place=None, press=None, **meta):
    torch.save({"way": torch.as_tensor(way)} | ({} if place is None else {"place": torch.as_tensor(place)}) | ({} if press is None else {"press": torch.as_tensor(press)}) | meta, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def main(a):
    cfg = load(a.game)["teach"]
    run, pool = Path(a.run), Path(a.run) / "pool"
    store, dev, rng = pool / "taught", torch.device(a.device), np.random.default_rng(a.seed)
    store.mkdir(parents=True, exist_ok=True)
    out = run / "teach"
    out.mkdir(exist_ok=True)
    (out / "STOP").unlink(missing_ok=True)
    s2 = S2(model=a.model, effort=a.effort, base=BASE, instructions=DEV, log=str(out / "s2.jsonl"), timeout=900, workers=6, max_weekly=a.max_weekly)
    aim, book, pending, fresh = store / "goal.json", store / "notes.txt", [], 0
    goal = json.load(open(aim)) if aim.exists() else {"star": json.load(open(REPO / cfg["goal"]))["answer"]["star"], "held": list(cfg.get("held", []))}
    notes = book.read_text().strip() if book.exists() else ""
    records = [json.loads(x) for x in open(store / "records.jsonl")] if (store / "records.jsonl").exists() else []
    t0, n, since, rounds, way, taken, watch, far, seen_at = time.time(), a.n, {}, 0, None, {}, [], 0, []
    log = lambda row: (open(out / "teach.jsonl", "a").write(json.dumps(row) + "\n"), print(json.dumps(row), flush=True))

    def keep(path, obj):
        path.with_suffix(".tmp").write_text(obj if isinstance(obj, str) else json.dumps(obj, indent=1))
        path.with_suffix(".tmp").replace(path)

    def learn_the_way():
        if goal.get("know") is None and a.know:
            goal["know"] = s2.ask(brief(cfg["context"], goal), [], schema=KNOW, key=f"know{len(goal.get('held', []))}", effort=a.know, timeout=900).result()
            keep(aim, goal)
            log({"goal": goal["star"], "held": goal.get("held", []), "places": [p["name"] for p in (goal["know"] or {}).get("places", [])]})
        return goal.get("know")

    try:
        know = learn_the_way()
        while not (pool / "policy.pt").exists() and not (out / "STOP").exists():
            time.sleep(1)
        net, updates = read_net(pool / "policy.pt", dev)
        (way, where, press), fit = refit(net, store, dev, a.alpha, a.cap, goal["star"])
        if way is not None:
            publish(way, pool / "way.pt", where, press, updates=updates, **fit)
        log({"round": -1, "minutes": round((time.time() - t0) / 60, 1), "updates": updates, "fit": fit})
        while not (out / "STOP").exists() and time.time() - t0 < a.minutes * 60:
            until = time.time() + (a.first if rounds == 0 else a.every) * 60
            while time.time() < until and not (out / "STOP").exists():
                time.sleep(2)
            if (out / "STOP").exists():
                break
            net, updates = read_net(pool / "policy.pt", dev)
            cands, before = [], s2.tokens
            for actor in sorted(run.glob("A[0-9]*")):
                events = [json.loads(x) for x in open(actor / "events.jsonl")] if (actor / "events.jsonl").exists() else []
                for e in [e for e in events if e.get("kind") == "objective"][taken.get(actor.name, 0):]:
                    film = Film(actor)
                    if film.last() < int(e["at"]) + 2 * STEP:
                        break
                    taken[actor.name] = taken.get(actor.name, 0) + 1
                    shown = film.frames(int(e["body"]), [(int(e["at"]) // STEP + j) * STEP for j in (-2, -1, 0, 1)])
                    ans = s2.ask(what_next(cfg["context"], goal), [sheet([shown])], schema=NEXT, key=f"r{rounds}star", effort=a.know or "medium", scale=1, timeout=900).result() if shown is not None else None
                    log({"star_counter_rose": actor.name, "body": int(e["body"]), "at": int(e["at"]), "teacher": ans})
                    if ans and ans["taken"].strip().lower() != "none" and ans["star"].strip() and ans["star"] != goal["star"]:
                        goal = {"star": ans["star"].strip(), "held": goal.get("held", []) + [f"{ans['taken'].strip()}"], "course": ans["course"], "why": ans["why"]}
                        notes, fresh, pending, way, watch, far, seen_at = "", 0, [], None, [], 0, []
                        keep(aim, goal)
                        keep(book, "")
                        publish(np.zeros(net.d, np.float32), pool / "way.pt", updates=updates, goal=goal["star"])
                        know = learn_the_way()
            ready = [(p, fs) for p in pending for fs in [[p[1].frames(p[2], [p[3] + off + STEP * j for j in range(K)]) for off in (0, *LATER)]]
                     if all(f is not None for f in fs) and p[0].live(p[3]) and not np.asarray(p[0].first[np.arange(p[3] + 1, p[3] + LATER[-1] + STRETCH) % p[0].c, p[2]]).any()]
            asked = [(part, s2.ask(what_followed(cfg["context"], goal, [(p[4], p[5]) for p, _ in part]), [sheet(fs, labels=[f"{k + 1}{x}" for x in "abc"]) for k, (_, fs) in enumerate(part)],
                                   schema=AFTER, key=f"r{rounds}o{g}", scale=1, timeout=900)) for g in range(0, len(ready), GROUP) for part in [ready[g:g + GROUP]]]
            if ready:
                cv2.imwrite(str(out / f"after_r{rounds:03d}.jpg"), sheet(ready[0][1], labels=["1a", "1b", "1c"])[..., ::-1])
            pending = []
            for part, f in asked:
                for e in ((f.result() or {}).get("moments", [])):
                    if not 1 <= int(e["moment"]) <= len(part):
                        continue
                    p = part[int(e["moment"]) - 1][0]
                    records.append({"goal": goal["star"], "place": p[4], "next": p[5], "reached": e["reached"], "after": e["after"], "tape": Path(p[0].path).name, "body": p[2], "t": p[3]})
                    fresh += 1
                    with open(store / "records.jsonl", "a") as fh:
                        fh.write(json.dumps(records[-1]) + "\n")
            mine = [r for r in records if r.get("goal", goal["star"]) == goal["star"]]
            if fresh >= a.reflect and len(mine) >= a.reflect:
                ans = s2.ask(reflect(cfg["context"], goal, mine[-150:], know), [], schema=NOTES, key=f"r{rounds}notes", effort="medium", timeout=900).result()
                if ans and ans["notes"].strip():
                    notes, fresh = ans["notes"].strip(), 0
                    keep(book, notes)
                    (out / f"notes_r{rounds:03d}.txt").write_text(notes)
            for actor in sorted(run.glob("A[0-9]*")):
                tapes = sorted(glob.glob(str(pool / f"{actor.name}-*")))
                if not actor.is_dir() or not tapes:
                    continue
                tp, film = Tape(tapes[0]), Film(actor)
                last = film.last()
                cands += [(tp, film, b, t) for b, t in candidates(tp, last, since.get(tp.key, 0), rng, a.cands // 2)]
                since[tp.key] = max(since.get(tp.key, 0), last - a.window)
            if len(cands) < n:
                continue
            ahead = [(tp, film, b, t + (STRETCH - 1) * j) for tp, film, b, t in watch for j in (1, 2, 3)]
            ahead = [c for c in ahead if c[0].live(c[3]) and whole(c[0], c[2], c[3], c[1].last())][:n // 4]
            cands = ahead + cands
            hm = states(net, [lambda c=c: window(c[0], c[2], c[3]) for c in cands], dev)
            said = (hm[:, -1] - hm[:, 0]) @ way if way is not None else np.zeros(len(cands), np.float32)
            front = list(range(len(ahead)))
            top = [int(i) for i in np.argsort(-said) if i >= len(ahead)][:n // 2] if way is not None and a.top else []
            rest = [int(i) for i in rng.permutation(len(cands)) if i >= len(ahead) and i not in set(top)][:n - len(top) - len(front)]
            picked = [(i, "front") for i in front] + [(i, "top") for i in top] + [(i, "even") for i in rest]
            picked = [picked[i] for i in rng.permutation(len(picked))]
            wins = {i: window(cands[i][0], cands[i][2], cands[i][3]) for i, _ in picked}
            jobs, rows, unsure = [], [], []
            for c in range(0, len(picked), ROWS):
                part = picked[c:c + ROWS]
                shown = [cands[i][1].frames(cands[i][2], [cands[i][3] + STEP * j for j in range(K)]) for i, _ in part]
                kept = [(p, f) for p, f in zip(part, shown) if f is not None]
                if not kept:
                    continue
                imgs = [sheet([f for _, f in kept[i:i + PER]], first=i + 1) for i in range(0, len(kept), PER)]
                if c == 0:
                    cv2.imwrite(str(out / f"sheet_r{rounds:03d}.jpg"), imgs[0][..., ::-1])
                jobs.append(([p for p, _ in kept], s2.ask(prompt(cfg["context"], goal, len(kept), notes, know), imgs, schema=SCHEMA, key=f"r{rounds}c{c // ROWS}", scale=1, timeout=900)))
            for part, f in jobs:
                ans = f.result()
                for e in (ans or {}).get("rows", []):
                    if not 1 <= int(e["row"]) <= len(part):
                        continue
                    i, how = part[int(e["row"]) - 1]
                    tp, _, b, t = cands[i]
                    name = store / f"{tp.key}-{b}-{t}.npz"
                    does = f"{e['place']} -> {e['next']}"
                    with open(name.with_suffix(".tmp"), "wb") as fh:
                        np.savez(fh, gain=np.float32(e["gain"]), does=does, at=np.int16(e["at"]), goal=goal["star"], stick=np.int8(e["stick"] if 0 <= int(e["stick"]) <= 12 else -1), button=e["button"], **wins[i])
                    if how == "even":
                        unsure.append((not e["known"], (tp, cands[i][1], b, t, e["place"], e["next"])))
                    name.with_suffix(".tmp").replace(name)
                    rows.append({"how": how, "gain": int(e["gain"]), "at": int(e["at"]), "stick": int(e["stick"]), "button": e["button"], "said": round(float(said[i]), 3), "does": does, "tape": Path(tp.path).name, "body": b, "t": t})
            pending = ([p for new, p in unsure if new] + [p for new, p in unsure if not new][:a.follow // 4])[:a.follow]
            seen_at = seen_at + [r["at"] for r in rows]
            far = max([0] + [k for k in set(seen_at) if seen_at.count(k) >= 3])
            seen = {(Path(c[0].path).name, c[2], c[3]): c for c in cands}
            watch = [seen[r["tape"], r["body"], r["t"]] for r in sorted(rows, key=lambda r: -r["at"]) if far > 0 and r["at"] >= far - 1][:n // 4]
            even = [r for r in rows if r["how"] == "even" and r["gain"] != 0]
            agree = float(np.mean([np.sign(r["said"]) == np.sign(r["gain"]) for r in even])) if even and way is not None else None
            tops = [r for r in rows if r["how"] == "top"]
            del wins
            (way, where, press), fit = refit(net, store, dev, a.alpha, a.cap, goal["star"])
            if way is not None:
                publish(way, pool / "way.pt", where, press, updates=updates, **fit)
            log({"round": rounds, "minutes": round((time.time() - t0) / 60, 1), "updates": updates, "asked": len(picked), "judged": len(rows), "calls": len(jobs), "tokens": int(s2.tokens - before),
                 "weekly_meter_percent": s2.meter(), "records": len(records), "notes_chars": len(notes), "to_follow": len(pending), "not_in_notes": sum(new for new, _ in unsure), "even_committed": len(even), "read_agrees_on_even": None if agree is None else round(agree, 3),
                 "top_mean_gain": round(float(np.mean([r["gain"] for r in tops])), 3) if tops else None, "top_mean_said": round(float(np.mean([r["said"] for r in tops])), 3) if tops else None,
                 "gains": {str(v): sum(r["gain"] == v for r in rows) for v in (-2, -1, 0, 1, 2)}, "furthest_place": far, "watched": len(watch), "front_judged": sum(r["how"] == "front" for r in rows),
                 "at": {str(k): sum(r["at"] == k for r in rows) for k in sorted({r["at"] for r in rows})},
                 "stick": {str(k): sum(r["stick"] == k for r in rows) for k in sorted({r["stick"] for r in rows})}, "button": {k: sum(r["button"] == k for r in rows) for k in sorted({r["button"] for r in rows})}, "fit": fit})
            with open(out / "judged.jsonl", "a") as fh:
                for r in rows:
                    fh.write(json.dumps({"round": rounds} | r) + "\n")
            if agree is not None and len(even) >= 8:
                n = max(a.n // 4, n // 2) if agree >= a.enough else min(a.n, 2 * n) if agree < a.enough - 0.1 else n
            rounds += 1
    finally:
        print(json.dumps(s2.stats()), flush=True)
        s2.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="A teacher judges short stretches of a run's own play: where is the player, what should they head for next, did they get closer to it? It is shown what followed a sample of them and keeps its own notes of what worked (pool/taught/notes.txt), which stand before every later question. A line through the network's own state is refitted so that its rise over each judged stretch matches the judgement, and published to the run's pool, where the learner pays its change")
    ap.add_argument("--run", required=True, help="a training run: its actors' folders A* hold the archived frames, its pool the tapes, the published network and the judged stretches (pool/taught)")
    ap.add_argument("--game", default="sm64")
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--first", type=float, default=4.0, help="minutes before the first round")
    ap.add_argument("--every", type=float, default=8.0, help="minutes between rounds")
    ap.add_argument("--n", type=int, default=64, help="stretches a round: up to a quarter are the next 6, 12 and 18 seconds of the bodies last judged at the furthest places of the teacher's list, half the line's top picks, the rest drawn evenly from the play since the last round; halved while the line agrees with the teacher on the even ones")
    ap.add_argument("--top", type=int, default=1, help="0: no stretch is picked for the teacher because the line rose most over it (in c2 145 of 192 such picks were one act, entering the painting, and the fleet learned to repeat it)")
    ap.add_argument("--cands", type=int, default=2000, help="sampled stretches of recent play the round chooses from")
    ap.add_argument("--window", type=int, default=6000, help="ticks of recent play a round draws from")
    ap.add_argument("--enough", type=float, default=0.85, help="agreement of the line with the teacher on evenly drawn stretches at which a round shrinks")
    ap.add_argument("--alpha", type=float, default=1000.0, help="ridge of the fit, on standardised changes of state")
    ap.add_argument("--cap", type=int, default=1500, help="most recent judged stretches a refit reads")
    ap.add_argument("--model", default="gpt-6.2-astra")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--follow", type=int, default=24, help="most evenly drawn stretches a round whose next two half-minutes the teacher is shown, to record whether the body got where it was headed: those its notes do not yet settle, and a quarter as many of the settled ones")
    ap.add_argument("--reflect", type=int, default=24, help="new records after which the teacher rewrites its notes from the latest 150")
    ap.add_argument("--know", default="medium", help="effort of the one call a goal in which the teacher writes what it knows of the way to the star (the places in order, what looks like the way and is not, the last step); it stands before every question. Empty: the teacher judges without it")
    ap.add_argument("--max-weekly", type=int, default=96, help="the teacher's weekly meter, in percent, at which calls stop")
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
