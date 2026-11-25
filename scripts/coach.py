import argparse
import contextlib
import fcntl
import glob
import io
import json
import os
import re
import sys
import time
import zipfile
import zlib
from types import SimpleNamespace
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import BAND, PLACES, Net, Places, Tape, load_net, publish, read_window, renumber, stack_windows, unroll, where_at, where_loss, widen, wonders
from couch.configs import load

REPO = Path(__file__).resolve().parents[1]
BASE = ("You are an expert video-game analyst. You look carefully at every image you are given, frame by frame, and reason about what each "
        "one shows and how the frames connect in time before you answer. You answer with the requested JSON only.")
DEV = "Review the recording you are given and answer with the requested JSON. Do not run commands and do not read or write files."
SCHEMA = {"type": "object", "properties": {"rows": {"type": "array", "items": {"type": "object", "properties": {"row": {"type": "integer"}, "place": {"type": "string"}, "at": {"type": "integer"},
          "sure": {"type": "boolean"}}, "required": ["row", "place", "at", "sure"], "additionalProperties": False}}}, "required": ["rows"], "additionalProperties": False}
FIRST = ("beyond", "top", "far", "front", "confirm")  # the order pending moments are asked in: the top of the fleet's play first, the newest first within a kind
STAGES = {"type": "object", "properties": {"stages": {"type": "array", "items": {"type": "object", "properties": {"after": {"type": "string"}, "name": {"type": "string"}, "looks": {"type": "string"},
          "do": {"type": "string"}, "others": {"type": "string"}}, "required": ["after", "name", "looks", "do", "others"], "additionalProperties": False}}}, "required": ["stages"], "additionalProperties": False}
REFINE = {"type": "object", "properties": {"places": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "looks": {"type": "string"},
          "do": {"type": "string"}, "part": {"type": "integer"}}, "required": ["name", "looks", "do", "part"], "additionalProperties": False}}}, "required": ["places"], "additionalProperties": False}
KNOW = {"type": "object", "properties": {"places": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "looks": {"type": "string"}, "do": {"type": "string"}},
        "required": ["name", "looks", "do"], "additionalProperties": False}}, "not_the_way": {"type": "array", "items": {"type": "string"}}, "last_step": {"type": "string"}},
        "required": ["places", "not_the_way", "last_step"], "additionalProperties": False}
NEXT = {"type": "object", "properties": {"star_taken": {"type": "boolean"}, "taken": {"type": "string"}, "taken_course": {"type": "string"}, "already_held": {"type": "boolean"},
        "star": {"type": "string"}, "course": {"type": "string"}, "why": {"type": "string"}},
        "required": ["star_taken", "taken", "taken_course", "already_held", "star", "course", "why"], "additionalProperties": False}
STEP, FRAMES, KEEP, GAP, PER, ROWS = 20, 4, 10, 300, 3, 12


def words(s):
    """A name as the teacher may write it again: case, apostrophes, punctuation and spacing ignored (brackets kept as words)."""
    return " ".join(re.sub(r"[^0-9a-z ]+", " ", re.sub(r"['\u2018\u2019`]", "", str(s).casefold())).split())


def norm(s):
    """A star's name without a trailing course in brackets or a leading "Course ...:"."""
    return words(re.sub(r"^\s*course[^:]*:\s*", "", re.sub(r"\s*\([^)]*\)\s*$", "", str(s)), flags=re.IGNORECASE))


def key(name, course=""):
    """A star's name and course. A trailing bracket is the course unless the teacher gave a course it cannot be (then it is part of the name)."""
    m = re.search(r"\(([^)]*)\)\s*$", str(name))
    bracket = words(m.group(1)) if m else ""
    if course and bracket and not fits(bracket, words(course)):
        return words(re.sub(r"^\s*course[^:]*:\s*", "", str(name), flags=re.IGNORECASE)), words(course)
    return norm(name), words(course) or bracket


GENERIC = {"course", "star", "act", "level", "world", "stage", "the", "of", "a"}


def fits(c, d):
    """Two courses (as words) that do not contradict each other: written two ways ('BoB', 'Course 1') they share a word or name no place at all;
    'Jolly Roger Bay' and 'Dire, Dire Docks' do not."""
    a, b = ({w for w in x.split() if w not in GENERIC and not w.isdigit()} for x in (c, d))
    return not a or not b or bool(a & b) or any(u.startswith(v) or v.startswith(u) for u in a for v in b)


def same(x, y):
    """Two keys name the same star: the same name and courses that fit."""
    return bool(x[0]) and x[0] == y[0] and (not x[1] or not y[1] or fits(x[1], y[1]))


def ladder_of(goal):
    """The goal and its ladder as the store and the learner key them: (goal, place names)."""
    return (goal["star"], tuple(p["name"] for p in goal["know"]["places"]))


def names_of(goal):
    return json.dumps([p["name"] for p in goal["know"]["places"]])


@contextlib.contextmanager
def locked(store):
    """One writer of the store at a time: stages, progress, and the filing step of ask and confirm."""
    with open(Path(store) / ".lock", "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def save(path, **arrays):
    """np.savez through a temporary name, so that no reader sees half a file."""
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def choice(places, k):
    return 1 <= k <= len(places) and bool(places[k - 1].get("others"))


def setting(context, goal):
    held = goal.get("held", [])
    return context + (f" The player holds {len(held)} star{'s' * (len(held) != 1)}: {'; '.join(held)}." if held else " The player holds no star yet.") + f" The player's goal now is the star \"{goal['star']}\"."


def coach(know):
    places = " ".join(f"{i + 1}. {p['name']}: {p['looks']} Do: {p['do']}" + (f" (A choice. With an option highlighted that would not lead to this goal, given what the player holds, or with none shown yet, the player has not made this step and is still at {i}: {p['others']})"
                                                                             if p.get("others") else "") for i, p in enumerate(know["places"]))
    return (" What a coach who has finished this game says of the way to this star (the coach's knowledge of the game, not the player's own findings). The places on the way, in order: " + places +
            " Not the way: " + " ".join(know["not_the_way"]) + " The last step: " + know["last_step"])


def choices(context, goal):
    return (setting(context, goal) + coach(goal["know"]) + " A child playing this game for the first time also passes screens where the game asks for a choice on the way to this star: which "
            "level, mission, act or star to play, where to travel, which answer to give. Name every such screen the player must pass on the way where the choice decides whether this star can "
            "be reached: the place of the coach's list it comes right after (after: that place's name exactly as written above, or \"start\" when it comes before the first), a short name, "
            "what the screen looks like with an option highlighted that leads to this goal, so that it can be recognised in a single frame (looks), what to press there to take it (do), "
            "and how a frame differs when the option highlighted would not lead to this goal, given what the player already holds, or when no option is shown yet (others). Leave out "
            "screens that ask nothing, screens where every option the player can pick leads to this goal, and places already on the list. "
            "Answer with JSON {\"stages\": [{\"after\": ..., \"name\": ..., \"looks\": ..., \"do\": ..., \"others\": ...}, ...]} ([] when the way has no such screen).")


def brief(context, goal):
    return (setting(context, goal) + " You know this game well. Write what a coach who has finished it would tell a new player before this goal. First the places on the way, in order, from where a "
            "life begins to the moment the goal is reached: for each a short name, what it looks like on the screen so that it can be recognised in a single frame of the player's own play (looks), and "
            "what to do there with the controller to get to the next one, with what hurts or throws the player back (do). Leave no step out: a new player gets lost between any two places that are far "
            "apart, so name every stretch of ground, bridge, slope, turn and gate that is passed, and the stages of the last fight. Then the things that look like the way and are not, each with how to "
            "tell it from the way and where to go instead (not_the_way). Then exactly how the last step is done, button by button, and what undoes it (last_step). Be concrete and complete: this text "
            "will stand before every later question about the player's play. Answer with JSON {\"places\": [{\"name\": ..., \"looks\": ..., \"do\": ...}, ...], \"not_the_way\": [...], \"last_step\": ...}.")


def finer(context, goal, top, upto=None):
    n = len(goal["know"]["places"]) if upto is None else upto
    return (setting(context, goal) + coach(goal["know"]) + f" The player's own play reaches place {top} of this list often and almost never gets past it, and places this long tell nothing "
            f"of how far along them the player is. Rewrite place {top}" + (f" and every place after it, to place {n}," if n > top else "") + " so that each new place is a stretch a running player crosses in about ten "
            "seconds: cut a long climb, ledge, path or corridor at each bend, gap, ledge and change of side, and name each new place by what is seen beside and below it, so that it can be "
            "recognised in a single frame of the player's own play (looks), with what to do there to get to the next one and what throws the player back (do). Keep a place that is "
            "already that short, every choice screen and each stage of the last fight as one place each, in their own words. For each new place say which place of the list above it "
            f"is part of (part: its number, from {top} to {n}, in order). Answer with JSON {{\"places\": [{{\"name\": ..., \"looks\": ..., \"do\": ..., \"part\": ...}}, ...]}}.")


def refined(know, top, found, upto=None):
    """The ladder with place top and every place after it replaced by the teacher's finer places. was[j] is the old number of new place j: the first new place of each
    old place keeps that place's name and number (the place reading's row carries over to it), the others are new (0). The teacher's own name for a first place goes
    in front of its looks."""
    old = know["places"]
    upto = len(old) if upto is None else upto
    parts = [int(x["part"]) for x in found]
    if not found or parts != sorted(parts) or set(parts) != set(range(top, upto + 1)):
        raise SystemExit(f"the finer places must cover places {top} to {upto} in order: {parts}")
    new, was, seen = list(old[:top - 1]), list(range(top)), set()
    for x, k in zip(found, parts, strict=True):
        place = {"name": x["name"], "looks": x["looks"], "do": x["do"]}
        if k not in seen:
            place = place | {"name": old[k - 1]["name"], "looks": f"{x['name']}: {x['looks']}"}
        if old[k - 1].get("others"):
            place["others"] = old[k - 1]["others"]
        new.append(place)
        was.append(0 if k in seen else k)
        seen.add(k)
    new, was = new + list(old[upto:]), was + list(range(upto + 1, len(old) + 1))
    names = [words(p["name"]) for p in new]
    if len(set(names)) < len(names):
        raise SystemExit(f"two places would share a name: {[p['name'] for p in new]}")
    if len(new) >= PLACES:
        raise SystemExit(f"a ladder of {len(new)} places does not fit the place reading's {PLACES - 1}")
    return new, was


def requeue(store, goal, top, upto=None):
    """Every frame placed at place top or after it goes back to the teacher (pending, with its moment's frames from the run's archive) and out of the store until it is
    placed again on the finer ladder; a frame whose run no longer has its archive is set aside. Call it holding the store's lock."""
    back, aside, old = store / "pending", store / "requeued" / time.strftime("%m%d%H%M%S"), names_of(goal)
    upto = len(goal["know"]["places"]) if upto is None else upto
    back.mkdir(exist_ok=True)
    aside.mkdir(parents=True, exist_ok=True)
    moved, lost, names = 0, 0, []
    for f in sorted(store.glob("*.npz")):
        try:
            with np.load(f) as z:
                d = {k: z[k] for k in z.files}
        except (OSError, ValueError, EOFError, zipfile.BadZipFile):
            continue
        if str(d["goal"]) != goal["star"] or str(d.get("ladder", old)) != old or not top <= int(d["at"]) <= upto or "run" not in d:
            continue
        run = Path(str(d["run"]))
        run = run if run.is_absolute() else REPO / run
        end = int(d["t"]) - int(d["t"]) % STEP  # the archive keeps a frame every STEP ticks; a frontier clip's end may fall between
        fs = frames(archive(run / str(d["actor"])), int(d["body"]), [end - STEP * j for j in range(FRAMES - 1, -1, -1)])
        if fs is not None:
            np.savez(back / f.name, tok=d["tok"], frames=np.stack(fs), run=d["run"], actor=d["actor"], body=d["body"], t=d["t"], kind=d.get("kind", "even"), phi=np.float32(0), ent=np.float32(0))
            moved += 1
            names.append(f.name)
        else:
            lost += 1
        f.rename(aside / f.name)
    return moved, lost, names


def what_next(context, goal):
    return (setting(context, goal) + " The player's star counter has just risen. The image shows that moment of the player's own play: four frames in time order, one every two seconds. Say which star "
            "the player has just taken, by the name the game gives it (taken), and its course (taken_course); star_taken false and taken \"none\" when the frames do not show "
            "a star being taken; already_held true when it is one of the stars the player held before. Then, counting that star as held, say which star the player "
            "should go for next (star, by the name the game gives it, and course): the one that asks the least new ground and the fewest new skills beyond what getting the held stars has already "
            "taught (never one already held), and why. Answer with JSON {\"star_taken\": ..., \"taken\": ..., \"taken_course\": ..., \"already_held\": ..., \"star\": ..., "
            "\"course\": ..., \"why\": ...}.")


def question(context, goal, n):
    return (setting(context, goal) + coach(goal["know"]) + f" The images show {n} short stretches of the player's own play at the game's full resolution, one per row, numbered at the left; the numbering "
            "runs on from image to image. Each row is 4 frames in time order, one every 2 seconds, oldest on the left; the rows are unrelated moments, often of different lives. For every one say where "
            f"the player is at its end in a few words (place), and the number of the place in the coach's list where the player is at its end (at: 1 to {len(goal['know']['places'])}, or 0 when the player "
            "is at none of them, off the way; on a choice screen of the list, its number only while an option that leads to this goal is highlighted; on a pause or menu screen, where the "
            "player stands in the game behind it if that can be told, else 0 - a pause screen's overview of the level is not where the player is), and whether you are sure of that number "
            "(sure: false when the frames could as well be another place of the list, when the view is too close, too dark or turned away to tell, or when the number comes from the "
            "order of the list rather than from what is seen; an answer you are not sure of teaches nothing and is set aside). Answer with JSON {\"rows\": [{\"row\": ..., "
            "\"place\": ..., \"at\": ..., \"sure\": ...}, ...], one entry per stretch, by its number.")


def sheet(stretches, first=1):
    rows = []
    for n, fs in enumerate(stretches):
        tiles = [cv2.resize(np.ascontiguousarray(f), (320, 240), interpolation=cv2.INTER_NEAREST) for f in fs]
        row = np.concatenate(sum([[t, np.full((240, 6, 3), 255, np.uint8)] for t in tiles], [])[:-1], 1)
        tag = np.zeros((240, 56, 3), np.uint8)
        text = str(first + n)
        cv2.putText(tag, text, (4, 134), cv2.FONT_HERSHEY_SIMPLEX, 1.4 if len(text) < 2 else 0.9, (255, 255, 255), 3 if len(text) < 2 else 2, cv2.LINE_AA)
        rows.append(np.concatenate([tag, row], 1))
    gap = np.full((10, rows[0].shape[1], 3), 255, np.uint8)
    return np.concatenate(sum([[r, gap] for r in rows], [])[:-1], 0)


def rises(level, first):
    """The ticks [T, bodies] at which the place a body is at rose within a game session (progress's pay moves a little on about half of all ticks: it marks no step)."""
    rose = np.zeros(level.shape, bool)
    rose[1:] = (level[1:] > level[:-1]) & ~np.asarray(first, bool)[1:]
    return rose


def read_net(path, dev):
    s = torch.load(path, map_location="cpu", weights_only=False)
    net = Net(s["cfg"]["size"], s["cfg"]["ctx"], s["cfg"].get("button_floor", 0.01))
    net.load_state_dict(widen(s["net"])[0], strict=False)
    return net.to(dev).eval()


def archive(actor):
    shots = {}
    for f in sorted(glob.glob(str(actor / "archive" / "a*.npz"))):
        with np.load(f) as z:
            shots[int(Path(f).stem[1:])] = (f, int(z["n"]), int(z["stride"]), len(z["act"]))
    return shots


def frames(shots, body, ticks):
    out = []
    for t in ticks:
        hit = [(t0, v) for t0, v in shots.items() if t0 <= t < t0 + v[3] * v[2] and (t - t0) % v[2] == 0]
        if not hit:
            return None
        t0, (f, n, stride, _) = hit[0]
        r = (t - t0) // stride
        with np.load(f) as z:
            out.append(np.asarray(Image.open(io.BytesIO(z["jpg"][z["off"][r * n + body]:z["off"][r * n + body + 1]].tobytes())).convert("RGB")))
    return out


@torch.no_grad()
def snap(a):
    run, out, dev, rng = Path(a.run), Path(a.store) / "pending", torch.device(a.device), np.random.default_rng(a.seed)
    out.mkdir(parents=True, exist_ok=True)
    net = read_net(run / "pool" / "policy.pt", dev)
    if a.net:
        net.where.load_state_dict(read_net(Path(a.net), dev).where.state_dict())
    cands, tapes_of, screens = [], [], []
    for actor in sorted(run.glob("A[0-9]*")):
        tapes = sorted(glob.glob(str(run / "pool" / f"{actor.name}-*")))
        if not tapes:
            continue
        tp, shots = Tape(tapes[0]), archive(actor)
        if not shots:
            continue
        tapes_of.append((actor, tp, shots))
        lo, hi = max(tp.oldest + STEP * FRAMES, min(shots)), min(int(tp.t) - 1, max(t0 + v[3] * v[2] for t0, v in shots.items()) - 1)
        lit, first, cut = (np.asarray(getattr(tp, k)) for k in ("lit", "first", "cut"))
        for t in np.arange((lo // a.every + 1) * a.every, hi, a.every):
            span = np.arange(t - STEP * (FRAMES - 1), t + 1) % tp.c
            for b in np.flatnonzero(lit[span].all(0) & ~first[span[1:]].any(0) & ~cut[span].any(0)):
                cands.append((actor, tp, shots, int(b), int(t)))
            if a.screen:
                shown = lit[[(t - 1) % tp.c, t % tp.c]].all(0) & (~lit[np.arange(t - a.after, t - 1) % tp.c]).any(0) & ~first[span[1:]].any(0)
                if a.closes:
                    shown &= (~lit[np.arange(t + 1, t + a.closes + 1) % tp.c]).any(0) & (t + a.closes < int(tp.t))
                screens += [(actor, tp, shots, int(b), int(t)) for b in np.flatnonzero(shown)]
    if not cands:
        raise SystemExit("no candidate moments on tape")
    toks = np.stack([c[1].frames([c[4] % c[1].c], c[3])[0] for c in cands])
    phi, ent, argmax = [], [], []
    for i in range(0, len(toks), 512):
        y = net.where(torch.as_tensor(toks[i:i + 512]).to(dev)).float()
        p = y.softmax(-1)
        phi.append(where_at(y).cpu().numpy())
        ent.append(-(p * p.clamp(min=1e-9).log()).sum(-1).cpu().numpy())
        argmax.append(y.argmax(-1).cpu().numpy())
    phi, ent, argmax = np.concatenate(phi), np.concatenate(ent), np.concatenate(argmax)
    front, mark, high = np.zeros(len(cands), bool), {}, np.zeros(len(cands), np.int64)
    for actor, tp, shots in tapes_of:
        rows = np.arange(tp.oldest, int(tp.t))
        went, first = np.asarray(tp.went)[rows % tp.c].astype(np.float32), np.asarray(tp.first)[rows % tp.c]
        if os.path.exists(os.path.join(tp.path, "rung.npy")):
            level = np.asarray(tp.rung)[rows % tp.c].astype(np.float32)
        else:
            session = np.cumsum(first, 0)
            level = np.zeros_like(went)
            for b in range(tp.n):
                for k in np.unique(session[:, b]):
                    m = session[:, b] == k
                    level[m, b] = np.cumsum(went[m, b])
        mark[actor.name] = (rows, rises(level, first), level)
    edge = np.quantile(np.concatenate([v[2][v[1]] for v in mark.values()] or [np.zeros(1)]) if any(v[1].any() for v in mark.values()) else np.zeros(1), a.edge)
    for i, (actor, tp, shots, b, t) in enumerate(cands):
        rows, rose, level = mark[actor.name]
        j = t - rows[0]
        high[i] = int(level[j, b])
        lo = max(0, j - 10 * a.front_for)
        steps = np.flatnonzero(rose[lo:j - 19, b] & (level[lo:j - 19, b] >= edge)) if j - 19 > lo else []  # 2 to --front-for seconds after a rise at the edge
        front[i] = len(steps) > 0
    picked, taken = [], {}

    def take(order, k, kind):
        for i in order:
            if k <= 0:
                return
            actor, tp, shots, b, t = cands[i]
            near = taken.setdefault((actor.name, b), [])
            if any(abs(t - u) < GAP for u in near):
                continue
            near.append(t)
            picked.append((i, kind))
            k -= 1

    index = {(c[0].name, c[3], c[4]): i for i, c in enumerate(cands)}
    awe = np.full(len(cands), -np.inf)
    P, T = 448, 160
    for j in range(0, a.windows, 8):
        picks = []
        for _ in range(8):
            actor, tp, shots = tapes_of[rng.integers(len(tapes_of))]
            b = int(rng.integers(tp.n))
            lo, hi = tp.oldest + P + 64, int(tp.ready()[b]) - T - 1
            if hi > lo:
                picks.append((actor, tp, b, int(rng.integers(lo, hi))))
        if not picks:
            continue
        bt = {k: torch.as_tensor(v).to(dev) for k, v in stack_windows([read_window(tp, b, s0, T, P) for _, tp, b, s0 in picks]).items()}
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            h = unroll(net, bt)
        unsure, whole = wonders(net, h.float(), bt["pad"], P, T)
        top, rung = bt["top"][:, P:P + T].long(), bt["rung"][:, P:P + T].long()
        deep = (top > 0) & (rung >= top - BAND)  # the curiosity pay's own mask: the body's frontier on the goal's ladder
        unsure = torch.where(whole & bt["lit"][:, P:P + T] & deep, unsure, -float("inf")).cpu().numpy()
        for (actor, tp, b, s0), u in zip(picks, unsure, strict=True):
            for k in range(T):
                i = index.get((actor.name, b, s0 + k))
                if i is not None:
                    awe[i] = max(awe[i], float(u[k]))
    n0 = len(cands)
    cands += screens
    phi, ent, argmax = np.r_[phi, np.zeros(len(screens), np.float32)], np.r_[ent, np.zeros(len(screens), np.float32)], np.r_[argmax, np.full(len(screens), -1, np.int64)]
    rest = not getattr(a, "frontier", False)  # frontier: the teacher cannot answer now, so only the top of the fleet's play is kept for when it can
    if rest:
        take([n0 + i for i in rng.permutation(len(screens))], a.screen, "screen")
    top = max([k for k in np.unique(high) if (high >= k).sum() >= a.mass] or [0])
    take([i for i in rng.permutation(n0) if high[i] >= top and top > 0], a.n // 3, "top")
    take([i for i in rng.permutation(n0) if high[i] >= top and top > 0 and argmax[i] == 0], a.n // 6, "beyond")  # past the furthest place the reader knows: it reads nothing there yet
    take([i for i in rng.permutation(n0) if front[i]], a.n // 6, "front")
    if rest:
        take([i for i in rng.permutation(n0) if argmax[i] > 0], a.n // 3, "even")
        take(np.argsort(-awe)[:int(np.isfinite(awe).sum())], a.n // 6, "wonder")
    take(np.argsort(-phi[:n0]), a.far, "far")
    if rest:
        take(np.argsort(-ent[:n0]), a.unsure, "unsure")
        take(np.argsort(-ent[:n0]), a.n - 2 * (a.n // 3) - 2 * (a.n // 6), "unsure")
    stamp = time.strftime("%m%d%H%M%S")
    made = 0
    for i, kind in picked:
        actor, tp, shots, b, t = cands[i]
        fs = frames(shots, b, [t - STEP * j for j in range(FRAMES - 1, -1, -1)])
        if fs is None:
            continue
        keep = 1 if kind == "screen" else KEEP
        tok = tp.frames(np.arange(t - keep + 1, t + 1) % tp.c, b)
        np.savez(out / f"{stamp}-{actor.name}-{b}-{t}.npz", tok=tok, frames=np.stack(fs), run=str(run), actor=actor.name, body=b, t=t, kind=kind, phi=np.float32(phi[i]), ent=np.float32(ent[i]),
                 read=np.int16(argmax[i]))  # the reader's own reading when picked, before the teacher's answer can teach it: -1 on a screen just shown
        made += 1
    print(json.dumps({"candidates": len(cands), "pending": made, "edge": float(edge), "front": int(front.sum()), "top": int(top), "screens": len(screens), "kinds": {k: sum(x == k for _, x in picked) for k in ("screen", "top", "beyond", "front", "wonder", "far", "unsure", "even")}}))
    return int(top)


def ask(a):
    from couch.agent.s2 import S2
    store = Path(a.store)
    goal = json.load(open(store / "goal.json"))
    cfg = load(a.game)["teach"]
    only = getattr(a, "only", None)
    todo = [store / "pending" / f for f in only if (store / "pending" / f).exists()] if only else waiting(store, a.n, getattr(a, "kinds", ""), getattr(a, "least", 0.0))
    if not todo:
        raise SystemExit("nothing pending")
    (store / "seen").mkdir(exist_ok=True)
    s2 = S2(model=a.model, effort=a.effort, base=BASE, instructions=DEV, log=str(store / "s2.jsonl"), timeout=900, workers=6, max_weekly=a.max_weekly)
    jobs = []
    for i in range(0, len(todo), ROWS):
        part = todo[i:i + ROWS]
        shown = [np.load(f)["frames"] for f in part]
        imgs = [sheet(shown[j:j + PER], first=j + 1) for j in range(0, len(part), PER)]
        jobs.append((part, imgs, s2.ask(question(cfg["context"], goal, len(part)), imgs, schema=SCHEMA, key=f"place{i // ROWS}", scale=1, timeout=900)))
    try:
        answers = [(part, (f.result() or {}).get("rows", [])) for part, imgs, f in jobs]
        row = {"time": time.strftime("%F %T"), "asked": len(todo), "calls": len(jobs), "tokens": int(s2.tokens), "weekly_meter_percent": s2.meter()}
    finally:
        s2.close()
    placed, aside, n, read = 0, 0, len(goal["know"]["places"]), {}
    with locked(store):
        stale = ladder_of(json.load(open(store / "goal.json"))) != ladder_of(goal)
        for part, rows in ([] if stale else answers):
            for e in rows:
                if not 1 <= int(e["row"]) <= len(part) or not 0 <= int(e["at"]) <= n or not part[int(e["row"]) - 1].exists():
                    continue
                src = part[int(e["row"]) - 1]
                with np.load(src) as z:
                    cv2.imwrite(str(store / "seen" / f"{src.stem}.jpg"), sheet([z["frames"]], first=int(e["at"]))[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if not e.get("sure", True):  # kept out of the store: the reader learns only from placements the teacher is sure of (the first three at a new place make it readable)
                        (store / "unsure").mkdir(exist_ok=True)
                        (store / "unsure" / f"{src.stem}.json").write_text(json.dumps({"at": int(e["at"]), "place": e["place"], "kind": str(z["kind"])}))
                        aside += 1
                    else:
                        save(store / src.name, tok=z["tok"], at=np.int16(e["at"]), goal=goal["star"], ladder=names_of(goal), place=e["place"], run=z["run"], actor=z["actor"], body=z["body"],
                             t=z["t"], kind=z["kind"])
                        placed += 1
                        if "read" in z.files and int(z["read"]) >= 0:  # what the reader read when the moment was picked, before this answer could teach it
                            hit = read.setdefault(str(int(z["read"])), [0, 0])
                            hit[0], hit[1] = hit[0] + (abs(int(e["at"]) - int(z["read"])) <= 1 and (int(e["at"]) > 0) == (int(z["read"]) > 0)), hit[1] + 1
                if not e.get("sure", True):
                    src.rename(store / "unsure" / src.name)
                else:
                    src.unlink()
    row |= {"placed": placed, "set_aside_unsure": aside, "stale": stale, "reader_agreed": read}
    with open(store / "rounds.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def waiting(store, n, kinds="", least=0.0):
    """The pending moments to ask next: the top of the fleet's play first (FIRST), the newest first within a kind; kinds (a comma list) and least (the lowest
    reading of the place reader when the moment was picked) narrow them."""
    want, rows = {k for k in kinds.split(",") if k}, []
    for f in (Path(store) / "pending").glob("*.npz"):
        try:
            with np.load(f) as z:
                kind, phi = str(z["kind"]), float(z["phi"])
        except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
            continue
        if (not want or kind in want) and phi >= least:
            rows.append((FIRST.index(kind) if kind in FIRST else len(FIRST), f.name, f))
    rows.sort(key=lambda r: r[1], reverse=True)
    rows.sort(key=lambda r: r[0])
    return [f for _, _, f in rows[:n]]


def fit(a):
    dev, rng = torch.device(a.device), np.random.default_rng(a.seed)
    net, s, _ = load_net(a.ckpt, dev)
    places = Places(a.store)
    places.scan()
    on = (s["ladder"][0], tuple(s["ladder"][1])) if s.get("ladder") is not None else places.goal if a.on == "current" else None
    if on != places.goal:
        raise SystemExit(f"{a.ckpt} is on {'no recorded ladder (say --on current if it is the store’s)' if on is None else 'another ladder'}: shift it first")
    names = sorted(f.name for f in Path(a.store).glob("*.npz") if f.name in places.known)
    held = {f for f in names if zlib.crc32(f.rsplit("-", 1)[0].encode()) % 10 == 0}
    test, train = Places(a.store), Places(a.store)
    test.goal, test.known, train.goal, train.known = places.goal, set(names) - held, places.goal, held
    test.scan()
    train.scan()
    opt = torch.optim.Adam(net.where.parameters(), lr=a.lr)
    net.where.train()
    for i in range(a.steps):
        lb = {k: torch.as_tensor(v).to(dev) for k, v in train.batch(rng, 256).items()}
        loss, st = where_loss(net, lb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.where.eval()
    with torch.no_grad():
        at, tok = np.concatenate(test.at), np.concatenate(test.tok)
        got = np.concatenate([net.where(torch.as_tensor(tok[i:i + 512]).to(dev)).argmax(-1).cpu().numpy() for i in range(0, len(at), 512)])
    by = {int(k): f"{int((got[at == k] == k).sum())}/{int((at == k).sum())}" for k in np.unique(at)}
    s["net"], s["ladder"] = net.state_dict(), places.goal
    publish(s, a.out)
    print(json.dumps({"train_frames": len(train), "held_out_frames": len(at), "held_out_right": round(float((got == at).mean()), 3), "by_place": by, "false_high_2": round(float((got >= at + 2).mean()), 3), "last_train": st}))


def confirm(a):
    from couch.agent.s2 import S2
    run, store = Path(a.run), Path(a.store)
    goal = json.load(open(store / "goal.json"))
    places, cfg = goal["know"]["places"], load(a.game)["teach"]
    log = [json.loads(x) for x in open(run / "learn" / "learn.jsonl")]
    rows = [r for r in log[max([i for i, r in enumerate(log) if "goal_changed" in r] or [-1]) + 1:] if "kept_front" in r]
    todo = []
    for r in rows:
        key = r.get("file") or f"{json.load(open(run / 'pool' / r['kept_front'] / 'meta.json'))['meta']['id']}-{r['body']}-{r['at']}.npz"
        f = run / "pool" / "front" / key
        if not f.exists() or f.with_suffix(".ok").exists() or f.with_suffix(".no").exists() or next(f.parent.glob(f.stem + ".ok-*"), None):
            continue
        end = r["at"] // STEP * STEP
        fs = frames(archive(run / r["kept_front"].split("-")[0]), r["body"], [end - STEP * j for j in range(FRAMES - 1, -1, -1)])
        if fs is not None:
            todo.append((r, f, fs))
    if not todo:
        raise SystemExit("nothing to confirm")
    s2 = S2(model=a.model, effort=a.effort, base=BASE, instructions=DEV, log=str(store / "s2.jsonl"), timeout=900, workers=6, max_weekly=a.max_weekly)
    jobs = [(todo[i:i + ROWS], s2.ask(question(cfg["context"], goal, len(todo[i:i + ROWS])), [sheet([x[2] for x in todo[i:i + ROWS][j:j + PER]], first=j + 1) for j in range(0, len(todo[i:i + ROWS]), PER)],
                                       schema=SCHEMA, key=f"confirm{i // ROWS}", scale=1, timeout=900)) for i in range(0, len(todo), ROWS)]
    try:
        answers = [(part, (fut.result() or {}).get("rows", [])) for part, fut in jobs]
        row = {"time": time.strftime("%F %T"), "calls": len(jobs), "tokens": int(s2.tokens), "weekly_meter_percent": s2.meter()}
    finally:
        s2.close()
    out = {"ok": 0, "no": 0, "filed": 0}
    with locked(store):
        if ladder_of(json.load(open(store / "goal.json"))) != ladder_of(goal):
            raise SystemExit("the ladder changed while the teacher answered; the clips wait for the next round")
        for part, rows in answers:
            for e in rows:
                if not 1 <= int(e["row"]) <= len(part) or not 0 <= int(e["at"]) <= len(places):
                    continue
                r, f, fs = part[int(e["row"]) - 1]
                at, claimed = int(e["at"]), int(r["place"])
                # the frame shown ends up to 19 ticks before the step: within one place, except on a choice, where the place before is the wrong option
                sure = bool(e.get("sure", True))  # a placement the teacher is not sure of confirms nothing and is not filed
                ok = sure and at >= max(1, claimed - (0 if choice(places, claimed) else 1))
                f.with_suffix(".ok" if ok else ".no").write_text(json.dumps({"claimed": claimed, "at": at, "place": e["place"], "sure": sure}))
                out["ok" if ok else "no"] += 1
                if not sure:
                    continue
                end = int(r["at"]) // STEP * STEP
                with np.load(f) as z:
                    j = len(z["lit"]) - 1 - (int(r["at"]) - end)
                    if j < 0 or not z["lit"][j]:
                        continue
                    lo = j
                    while not (choice(places, at) or choice(places, at + 1)) and lo > max(0, j - KEEP + 1) and z["lit"][lo - 1]:
                        lo -= 1
                    # the label is the teacher's for the frame it saw: that frame, and the lit ticks just before it unless a choice screen is near
                    save(store / f"front-{run.name}-{f.stem}.npz", tok=z["tok"][lo:j + 1], at=np.int16(at), goal=goal["star"], ladder=names_of(goal), place=e["place"], run=str(run),
                         actor=r["kept_front"].split("-")[0], body=r["body"], t=end, kind="confirm")
                    out["filed"] += 1
    row |= {"confirm": out}
    with open(store / "rounds.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def splice(know, found):
    """The coach's ladder with the choice screens the teacher named put in right after the places they follow (names compared as words); was[j] is the old number of
    new place j (0: new or off the way)."""
    keys = [words(p["name"]) for p in know["places"]]
    lost = [x["after"] for x in found if words(x["after"]) != "start" and words(x["after"]) not in keys]
    if lost:
        raise SystemExit(f"choice screens after places not on the list: {lost}")
    new, was, seen = [], [0], set(keys)
    for i, p in enumerate([None, *know["places"]]):
        if p is not None:
            new.append(p)
            was.append(i)
        for x in found:
            if words(x["after"]) == ("start" if p is None else words(p["name"])) and words(x["name"]) not in seen:
                seen.add(words(x["name"]))
                new.append({k: x[k] for k in ("name", "looks", "do", "others")})
                was.append(0)
    if len(new) >= PLACES:
        raise SystemExit(f"a ladder of {len(new)} places does not fit the place reading's {PLACES - 1}")
    return new, was


def relabel(store, goal, new, was, write_goal=True):
    """Write the new ladder and renumber every frame placed on the old one (call it holding the store's lock). Resumable: the change waits in relabel.json until
    goal.json holds it, and each renumbered file carries the ladder it is numbered on, so a second pass never moves it again."""
    plan, old, fresh = store / "relabel.json", names_of(goal), json.dumps([p["name"] for p in new])
    if not plan.exists():
        (store / f"goal-{time.strftime('%m%d%H%M%S')}.json").write_text(json.dumps(goal, indent=1))
        plan.write_text(json.dumps({"goal": goal, "new": new, "was": was}))
    back = {o: j for j, o in enumerate(was) if o > 0} | {0: 0}
    moved, skipped = 0, []
    for f in sorted(store.glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            f.unlink(missing_ok=True)
            continue
        try:
            with np.load(f) as z:
                d = {k: z[k] for k in z.files}
        except (OSError, ValueError, EOFError, zipfile.BadZipFile):
            skipped.append(f.name)
            continue
        if str(d["goal"]) != goal["star"] or str(d.get("ladder", old)) != old:
            continue
        d["at"], d["ladder"] = np.int16(back.get(int(d["at"]), 0)), fresh
        save(f, **d)
        moved += 1
    if write_goal:
        now = json.load(open(store / "goal.json"))
        now = now | {"know": now["know"] | {"places": new}, "was": was}
        (store / "goal.tmp").write_text(json.dumps(now, indent=1))
        os.replace(store / "goal.tmp", store / "goal.json")
    plan.unlink()
    if skipped:
        print(json.dumps({"relabel_skipped_unreadable": skipped}), flush=True)
    return moved


def stages(a):
    from couch.agent.s2 import S2
    store = Path(a.store)
    if (store / "relabel.json").exists():
        p = json.load(open(store / "relabel.json"))
        with locked(store):
            now = json.load(open(store / "goal.json"))
            print(json.dumps({"resumed_relabel": relabel(store, p["goal"], p["new"], p["was"], write_goal=ladder_of(now) == ladder_of(p["goal"]))}), flush=True)
        return
    goal = json.load(open(store / "goal.json"))
    s2 = S2(model=a.model, effort=a.effort, base=BASE, instructions=DEV, log=str(store / "s2.jsonl"), timeout=900, workers=1, max_weekly=a.max_weekly)
    try:
        ans = s2.ask(choices(load(a.game)["teach"]["context"], goal), [], schema=STAGES, key="stages", effort=a.know, timeout=900).result()
        row = {"time": time.strftime("%F %T"), "stages": ans, "tokens": int(s2.tokens), "weekly_meter_percent": s2.meter()}
    finally:
        s2.close()
    with open(store / "rounds.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    if not ans or not ans.get("stages"):
        raise SystemExit(f"no choice screen named: {ans}")
    new, was = splice(goal["know"], ans["stages"])
    if len(new) == len(goal["know"]["places"]):
        raise SystemExit("every screen named is on the list already")
    with locked(store):
        if ladder_of(json.load(open(store / "goal.json"))) != ladder_of(goal):
            raise SystemExit("the goal or its ladder changed while the teacher answered; run stages again")
        moved = relabel(store, goal, new, was)
    print(json.dumps({"places": [p["name"] for p in new], "was": was, "relabelled": moved, "tokens": row["tokens"]}))


def refine(a):
    """The teacher rewrites the place where the fleet stalls, and every place after it, into stretches of about ten seconds of running; the store is renumbered (the
    first finer place of each old place keeps its number), the frames placed there go back to the teacher, and ask places them on the finer ladder. A learner
    follows the change live (its place reading carried over); a checkpoint is carried over with shift."""
    from couch.agent.s2 import S2
    store = Path(a.store)
    if (store / "relabel.json").exists():
        p = json.load(open(store / "relabel.json"))
        with locked(store):
            now = json.load(open(store / "goal.json"))
            print(json.dumps({"resumed_relabel": relabel(store, p["goal"], p["new"], p["was"], write_goal=ladder_of(now) == ladder_of(p["goal"]))}), flush=True)
    goal = json.load(open(store / "goal.json"))
    top, n = a.top, len(goal["know"]["places"])
    upto = n if getattr(a, "upto", 0) <= 0 else min(a.upto, n)
    if not 1 <= top <= upto:
        raise SystemExit(f"--top {top} is not a place of the ladder (1 to {n})")
    s2 = S2(model=a.model, effort=a.effort, base=BASE, instructions=DEV, log=str(store / "s2.jsonl"), timeout=900, workers=1, max_weekly=a.max_weekly)
    try:
        ans = s2.ask(finer(load(a.game)["teach"]["context"], goal, top, upto), [], schema=REFINE, key="refine", effort=a.know, timeout=900).result()
        row = {"time": time.strftime("%F %T"), "refine": [top, upto], "places": ans, "tokens": int(s2.tokens), "weekly_meter_percent": s2.meter()}
    finally:
        s2.close()
    with open(store / "rounds.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    if not ans or not ans.get("places"):
        raise SystemExit(f"no finer places: {ans}")
    new, was = refined(goal["know"], top, ans["places"], upto)
    with locked(store):
        if ladder_of(json.load(open(store / "goal.json"))) != ladder_of(goal):
            raise SystemExit("the goal or its ladder changed while the teacher answered; run refine again")
        back, lost, names = requeue(store, goal, top, upto)
        moved = relabel(store, goal, new, was)
        now = json.load(open(store / "goal.json"))
        now["refined"] = sorted(set(now.get("refined", [])) | {goal["know"]["places"][k - 1]["name"] for k in range(top, upto + 1)})
        (store / "goal.tmp").write_text(json.dumps(now, indent=1))
        os.replace(store / "goal.tmp", store / "goal.json")
    print(json.dumps({"places": [p["name"] for p in new], "was": was, "requeued": back, "set_aside": lost, "relabelled": moved, "tokens": row["tokens"]}), flush=True)
    if back and a.n > 0:
        ask(SimpleNamespace(**(vars(a) | {"n": back, "only": names})))


def shift(a):
    """Carry a network's place reading and step counts over to the renumbered ladder (a new place starts unread until the store teaches it). Only a network on the
    ladder before the last renumbering is shifted (one that records no ladder is taken to be on it); the output records the ladder it is on."""
    goal = json.load(open(Path(a.store) / "goal.json"))
    was, now = goal["was"], ladder_of(goal)
    before = [None] * (max(was) if was else 0)
    for j, o in enumerate(was):
        if o > 0:
            before[o - 1] = now[1][j - 1]
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    if s.get("ladder") is None and a.on != "before":
        raise SystemExit(f"{a.ckpt} records no ladder: say which it is on (--on before: the ladder before the last renumbering, then it is shifted; --on current: nothing to shift)")
    if s.get("ladder") is not None and (s["ladder"][0], tuple(s["ladder"][1])) != (now[0], tuple(before)):
        raise SystemExit(f"{a.ckpt} is on another ladder than the one before the last renumbering ({'the current one' if tuple(s['ladder'][1]) == now[1] else 'an older one'})")
    s["net"]["where.eye.9.weight"], s["net"]["where.eye.9.bias"] = renumber(s["net"]["where.eye.9.weight"], s["net"]["where.eye.9.bias"], was)
    if "stepped" in s:
        st = np.asarray(s["stepped"])
        s["stepped"] = np.array([st[o] if o > 0 or j == 0 else 0 for j, o in enumerate(was)] + [0] * (len(st) - len(was)), st.dtype)
    s["ladder"] = now
    publish(s, a.out)
    print(json.dumps({"out": a.out, "was": was}))


def way_to(s2, a, goal):
    """The teacher writes the way to a goal (its places in order, what is not the way, the last step), then names the choice screens on it. None when it does not
    answer; SystemExit when it writes a ladder the place reading cannot hold or a choice screen that cannot be placed, so a goal is never written without its choices."""
    context = load(a.game)["teach"]["context"]
    know = s2.ask(brief(context, goal), [], schema=KNOW, key=f"know{len(goal.get('held', []))}", effort=a.know, timeout=900).result()
    if know is None:
        return None
    if not know.get("places") or len(know["places"]) >= PLACES:
        raise SystemExit(f"a way of {len(know.get('places') or [])} places does not fit the place reading's {PLACES - 1}")
    found = s2.ask(choices(context, goal | {"know": know}), [], schema=STAGES, key=f"stages{len(goal.get('held', []))}", effort=a.know, timeout=900).result()
    if found is None:
        return None
    if found.get("stages"):
        know = know | {"places": splice(know, found["stages"])[0]}
    return goal | {"know": know}


def progress(a):
    """When the star counter of a body rises the teacher looks at that moment, says which star was taken and which to go for next, and writes the way to it. The
    store's new goal makes every learner clear its place reading and every actor start its ladder over; the old goal's frontier clips are retired. With no goal yet,
    the game's own first goal is written the same way. A rise is used up only once the teacher has answered it (a star taken that is not held already, and its next
    goal written, or nothing new); a rise it did not answer, or whose way it could not write, waits for the next round, and rises are taken in the order they came.
    Bodies whose own save lacks the star taken still play the old act until their actor starts again with the lineage's save (the next run); a rise the teacher keeps
    answering without a usable next goal is used up after three tries and noted in rounds.jsonl."""
    from couch.agent.s2 import S2
    run, store = Path(a.run), Path(a.store)
    aim, cfg = store / "goal.json", load(a.game)["teach"]
    seen_at = run / "teach" / "objective.json"
    seen = json.load(open(seen_at)) if seen_at.exists() else {}
    goal = json.load(open(aim)) if aim.exists() else None
    if (store / "relabel.json").exists():
        raise SystemExit("a renumbering of the ladder waits to be finished (coach stages); star rises wait for it")
    tried_at = run / "teach" / "tries.json"
    tried = json.load(open(tried_at)) if tried_at.exists() else {}
    rises = []
    for actor in sorted(run.glob("A[0-9]*")):
        rows = [json.loads(x) for x in open(actor / "events.jsonl")] if (actor / "events.jsonl").exists() else []
        rises += [(int(e.get("tick", 0)), actor, i, e) for i, e in enumerate(e for e in rows if e.get("kind") == "objective") if i >= seen.get(actor.name, 0)]
    rises.sort(key=lambda x: (x[0], x[1].name))
    if goal is not None and not rises:
        raise SystemExit("no star taken")
    used, new, notes = dict(seen), None, []
    s2 = S2(model=a.model, effort=a.effort, base=BASE, instructions=DEV, log=str(store / "s2.jsonl"), timeout=900, workers=2, max_weekly=a.max_weekly)
    try:
        if goal is None:
            try:
                new = way_to(s2, a, {"star": cfg.get("star") or json.load(open(REPO / cfg["goal"]))["answer"]["star"], "held": list(cfg.get("held", []))})
            except SystemExit as why:
                notes.append(str(why))
        held, waiting, shown, extra = [key(h) for h in (goal or {}).get("held", [])], set(), 0, []
        for _, actor, i, e in rises:
            if goal is None or new is not None or shown >= a.rises:
                break
            if actor.name in waiting:
                continue
            fs = frames(archive(actor), int(e["body"]), [(int(e["at"]) // STEP + j) * STEP for j in (-2, -1, 0, 1)])
            if fs is None:
                waiting.add(actor.name)
                continue
            shown += 1
            ans = s2.ask(what_next(cfg["context"], goal | {"held": goal.get("held", []) + extra}), [sheet([fs])], schema=NEXT, key=f"star{len(goal.get('held', []))}", effort=a.know,
                         scale=1, timeout=900).result()
            rid = f"{actor.name}:{i}"
            with open(store / "rounds.jsonl", "a") as fh:
                fh.write(json.dumps({"time": time.strftime("%F %T"), "star_counter_rose": actor.name, "body": int(e["body"]), "at": int(e["at"]), "teacher": ans}) + "\n")
            if ans is None:
                break                                  # the teacher did not answer (weekly cap, failure): the rise waits, and that is no try
            taken, star, aimed = key(ans["taken"], ans.get("taken_course", "")), key(ans["star"], ans.get("course", "")), key(goal["star"], goal.get("course", ""))
            named = ans["taken"].strip() + (f" ({ans['taken_course'].strip()})" if ans.get("taken_course", "").strip() and not re.search(r"\)\s*$", ans["taken"]) else "")
            owned = held + [key(x) for x in extra]
            fresh = bool(ans.get("star_taken")) and not ans.get("already_held") and taken[0] not in ("", "none") and not any(same(taken, h) for h in owned)
            if fresh and not (not star[0] or same(star, aimed) or same(star, taken) or any(same(star, h) for h in owned)):
                pass
            elif fresh and same(taken, aimed) and tried.get(rid, 0) + 1 < 3:
                tried[rid] = tried.get(rid, 0) + 1
                break                                  # the goal was taken but no next goal was named: asked again next round (three answers at most)
            elif fresh and same(taken, aimed):
                tried[rid] = tried.get(rid, 0) + 1
                used[actor.name] = i + 1                # the goal taken, three answers without a next goal: left for the owner (rounds.jsonl)
                notes.append(f"goal taken by {rid}, no next goal named in {tried[rid]} answers")
                continue
            else:
                if fresh:
                    extra.append(named)  # another star taken, the goal stays: it is held now
                used[actor.name] = i + 1
                continue
            unusable = False
            try:
                new = way_to(s2, a, {"star": ans["star"].strip(), "held": goal.get("held", []) + extra + [named], "course": ans["course"], "why": ans["why"]})
            except SystemExit as why:
                notes.append(str(why))
                unusable = True
            if new is None:
                tried[rid] = tried.get(rid, 0) + unusable  # only a way the teacher wrote and the ladder cannot take is a try; no answer is none
                if tried[rid] >= 3:
                    used[actor.name] = i + 1
                    notes.append(f"the way to {ans['star'].strip()} could not be written in {tried[rid]} answers")
                    continue
                break
            used[actor.name] = i + 1
        row = {"time": time.strftime("%F %T"), "goal": None if new is None else new["star"], "also_held": extra, "notes": notes, "tokens": int(s2.tokens), "weekly_meter_percent": s2.meter()}
    finally:
        s2.close()
    with open(store / "rounds.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    if new is None and extra and goal is not None:
        with locked(store):
            now = json.load(open(aim))
            if ladder_of(now) == ladder_of(goal) and not (store / "relabel.json").exists():
                (store / "goal.tmp").write_text(json.dumps(now | {"held": now.get("held", []) + extra}, indent=1))
                os.replace(store / "goal.tmp", aim)
            else:
                extra, used = [], dict(seen)
    if new is not None:
        with locked(store):
            if (store / "relabel.json").exists():
                raise SystemExit("a renumbering of the ladder waits to be finished (coach stages); the rise waits for the next round")
            now = json.load(open(aim)) if aim.exists() else None
            if (now is None) != (goal is None) or (now is not None and ladder_of(now) != ladder_of(goal)):
                raise SystemExit("the goal changed while the teacher answered; the rise waits for the next round")
            if goal is not None:
                (store / f"goal-{time.strftime('%m%d%H%M%S')}.json").write_text(json.dumps(goal, indent=1))
                front, n = run / "pool" / "front", len(goal.get("held", []))
                for clip in front.glob("*.npz"):
                    ok, no = clip.with_suffix(".ok"), clip.with_suffix(".no")
                    if ok.exists():
                        ok.rename(clip.with_suffix(f".ok-{n}"))
                    elif not no.exists() and not next(front.glob(clip.stem + ".ok-*"), None):
                        no.write_text(json.dumps({"retired": n}))
            (store / "goal.tmp").write_text(json.dumps(new, indent=1))
            os.replace(store / "goal.tmp", aim)
    seen_at.parent.mkdir(parents=True, exist_ok=True)
    seen_at.write_text(json.dumps(used))
    tried_at.write_text(json.dumps(tried))
    if new is None:
        raise SystemExit("no new goal")
    print(json.dumps(row | {"places": [p["name"] for p in new["know"]["places"]]}), flush=True)


def capped(a):
    """Whether the teacher can answer now: its weekly meter against the cap (read from the client; no call is made)."""
    from couch.agent.s2 import S2
    s2 = S2(model=a.model, effort=a.effort, timeout=30, workers=1, max_weekly=a.max_weekly)
    try:
        m = s2.meter()
    finally:
        s2.close()
    return m is not None and m >= a.max_weekly, m


def loop(a):
    """Every --round minutes beside a run: progress, confirm, snap, ask. While the teacher's meter is at its cap nothing is asked and only the moments at the top of
    the fleet's play are kept (pending) for when it can answer. The ladder is never rewritten here: a renumbering under a running learner changes its pay, and a
    frozen control beside it keeps the old numbers (11-25: a split at 08:44 left the next leg's learner with its place reading cleared); that is coach.py debrief,
    between legs."""
    run = Path(a.run)
    stop, t0 = run / "teach" / "STOP", time.time()
    stop.parent.mkdir(exist_ok=True)
    stop.unlink(missing_ok=True)
    sys.stdout.reconfigure(line_buffering=True)
    if getattr(a, "refine", 0):
        print(json.dumps({"note": "--refine is ignored: the ladder is rewritten between legs (coach.py debrief), never under a running learner"}), flush=True)
    while not stop.exists() and time.time() - t0 < a.minutes * 60:
        until = time.time() + a.round * 60
        while time.time() < until and not stop.exists():
            time.sleep(5)
        if stop.exists():
            break
        try:
            full, meter = capped(a)
        except Exception as why:
            full, meter = True, repr(why)[:200]
        if full:
            print(json.dumps({"capped": meter, "cap": a.max_weekly, "kept": "the top of the fleet's play only"}), flush=True)
        for step in ((snap,) if full else (progress, confirm, snap, ask)):
            try:
                step(SimpleNamespace(**(vars(a) | {"frontier": full})))
            except (SystemExit, Exception) as why:
                print(json.dumps({"skipped": step.__name__, "why": repr(why)[:500]}), flush=True)


def carries(has, now, aim):
    """What a learner does with a checkpoint whose place reading is on ladder `has` when the store is on `now` (both (goal, place names); aim: the store's goal.json):
    same, carried (one renumbering behind: the reading moves to the new numbers), cleared (another goal, or a ladder further behind: every frame reads off the way
    until the store teaches the reader again), or unstamped (a checkpoint that records no ladder is taken to be on the store's)."""
    if has is None:
        return "unstamped"
    if has == now:
        return "same"
    if has[0] != now[0]:
        return "new goal"
    was = aim.get("was")
    if was and len(was) == len(now[1]) + 1 and [now[1][j - 1] for j, o in sorted(enumerate(was), key=lambda x: x[1]) if o > 0] == list(has[1]):
        return "carried"
    return "cleared"


def check(a):
    """Before a launch: would this checkpoint's place reading survive the store's ladder? Exits 1 when a learner started from it would clear the reading on the
    same goal (shift it first, once for each renumbering it is behind) or when a renumbering of the store waits unfinished."""
    store = Path(a.store)
    goal = json.load(open(store / "goal.json"))
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    has = (s["ladder"][0], tuple(s["ladder"][1])) if s.get("ladder") is not None else None
    state = carries(has, ladder_of(goal), goal)
    row = {"ckpt": a.ckpt, "reading": state, "store_places": len(goal["know"]["places"]), "ckpt_places": None if has is None else len(has[1]),
           "relabel_unfinished": (store / "relabel.json").exists(), "staged_ladder": (store / "staged.json").exists(), "pending": len(list((store / "pending").glob("*.npz")))}
    print(json.dumps(row))
    if state == "cleared" or row["relabel_unfinished"]:
        raise SystemExit(1)


def seed(a):
    """Files the placed stretches of an older teacher store, each label carried over to this store's ladder by its place's name (0 when the place is not on it)."""
    store, src = Path(a.store), Path(a.source)
    store.mkdir(parents=True, exist_ok=True)
    if not (store / "goal.json").exists():
        goal = json.load(open(src / "goal.json"))
        (store / "goal.json").write_text(json.dumps({"star": goal["star"], "held": goal.get("held", []), "know": goal["know"]}, indent=1))
    goal = json.load(open(store / "goal.json"))
    mine, theirs = [words(p["name"]) for p in goal["know"]["places"]], [words(p["name"]) for p in json.load(open(src / "goal.json"))["know"]["places"]]
    made = 0
    with locked(store):
        for f in sorted(src.glob("*.npz")):
            with np.load(f) as z:
                if "at" not in z.files or "goal" not in z.files:
                    continue
                end = len(z["lit"]) - 2
                if not z["lit"][end - KEEP + 1:end + 1].all():
                    continue
                k = int(z["at"])
                at = mine.index(theirs[k - 1]) + 1 if 0 < k <= len(theirs) and theirs[k - 1] in mine else 0
                save(store / f"seed-{f.stem}.npz", tok=z["tok"][end - KEEP + 1:end + 1], at=np.int16(at), goal=str(z["goal"]), ladder=names_of(goal), place=str(z["does"]), run=str(src),
                     actor="", body=-1, t=-1, kind="seed")
                made += 1
    print(json.dumps({"seeded": made}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="The teacher places frames of the agent's own play on its ladder of places to the goal (the places from where a life begins to the star, in order, written "
                                             "once by the teacher from what it knows of the game). snap picks moments from a run's tapes without telemetry (evenly, where the network's own place reading is least sure, and "
                                             "where it reads furthest) and keeps each one's frame tokens and its last 6 s at 320 px; ask shows them to the teacher twelve to a call and files each frame it placed in the "
                                             "store, which every run's learner fits the place reading on; seed files the placed stretches of an older teacher store")
    ap.add_argument("what", choices=("snap", "ask", "seed", "fit", "confirm", "loop", "stages", "shift", "progress", "refine", "check"))
    ap.add_argument("--top", type=int, default=0, help="refine: the place where the fleet stalls; it and every place after it are rewritten into stretches of about ten seconds of running")
    ap.add_argument("--refine", type=int, default=0, help="loop: accepted and ignored (the ladder is rewritten between legs, coach.py debrief, never under a running learner)")
    ap.add_argument("--upto", type=int, default=0, help="refine: the last place rewritten (0: the last place of the ladder)")
    ap.add_argument("--front-for", type=int, default=60, help="snap: the front is a body's moments 2 to this many seconds after a paid step at the edge")
    ap.add_argument("--run", default="")
    ap.add_argument("--net", default="", help="snap: the network whose place reading picks moments (default: the run's published one)")
    ap.add_argument("--ckpt", default="", help="fit: the network whose place reading is fitted on the store")
    ap.add_argument("--out", default="", help="fit: where the fitted network is written")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--store", default=str(REPO / "runs/core/one/places"))
    ap.add_argument("--source", default=str(REPO / "runs/core/one/coached"))
    ap.add_argument("--game", default="sm64")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--round", type=float, default=20.0, help="loop: minutes between rounds (each round confirms new frontier clips, then snaps and asks --n moments)")
    ap.add_argument("--minutes", type=float, default=60.0, help="loop: minutes to run")
    ap.add_argument("--model", default="gpt-6.2-astra")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--know", default="medium", help="stages, progress: effort of the calls in which the teacher writes the way to a goal and names the choice screens on it")
    ap.add_argument("--on", default="", choices=("", "before", "current"), help="shift, fit: the ladder of a network that records none (before: the one before the last renumbering)")
    ap.add_argument("--rises", type=int, default=3, help="progress: star-counter rises shown to the teacher in a round (the first it confirms as a star taken sets the next goal)")
    ap.add_argument("--max-weekly", type=int, default=96)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--every", type=int, default=20, help="ticks between candidate moments of a body (a multiple of the archive's 20)")
    ap.add_argument("--far", type=int, default=0, help="moments drawn where the network's own place reading is furthest along")
    ap.add_argument("--unsure", type=int, default=0, help="moments drawn where the network's own place reading is least sure (ground unlike any the teacher placed)")
    ap.add_argument("--mass", type=int, default=200, help="the top is the furthest place on the ladder the actors' own tracker holds on at least this many candidate moments; a third of the moments are drawn there")
    ap.add_argument("--edge", type=float, default=0.9, help="the front is a body's moments 2 to --front-for s after a paid step on the ladder at or above this quantile of where the fleet's paid steps land")
    ap.add_argument("--windows", type=int, default=480, help="tape windows the network's own disagreement is read on to pick moments where its model is least sure")
    ap.add_argument("--screen", type=int, default=0, help="moments drawn on a screen just shown: lit after a dark run in the last --after ticks (menus, choice screens, the first look at a new scene); "
                                                             "only the shown frame's tokens are filed, since such a screen changes within a second")
    ap.add_argument("--after", type=int, default=20, help="ticks after a dark run in which a lit moment counts as a screen just shown")
    ap.add_argument("--closes", type=int, default=0, help="a screen just shown must also go dark again within this many ticks (a screen between two fades: menus, choice and title screens; 0: any)")
    ap.add_argument("--frontier", type=int, default=0, help="snap: 1 keeps only the top of the fleet's play (top, beyond, front, far), as the loop does while the teacher's meter is at its cap")
    ap.add_argument("--kinds", default="", help="ask: only pending moments of these kinds (a comma list of top, beyond, far, front, even, wonder, unsure, screen)")
    ap.add_argument("--least", type=float, default=0.0, help="ask: only pending moments the place reader read at least this far along when they were picked")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"snap": snap, "ask": ask, "seed": seed, "fit": fit, "confirm": confirm, "loop": loop, "stages": stages, "shift": shift, "progress": progress, "refine": refine, "check": check}[a.what](a)
