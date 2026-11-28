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
from couch import adapter
from couch.adapter.base import stick_dir
from couch.agent.one import HORIZONS, NA, NAMED, NB, PLACES, STICK, STILL, Net, Places, Reader, Tape, guessed, load_net, pad32, publish, read_window, renumber, stack_windows, unroll, widen
from couch.agent.pref import ActiveQuerySelector, PrefEnsemble, PrefStore, encode_clips_with_net, fit_pref_ensemble, load_pref_ensemble, save_pref_ensemble
from couch.configs import load

REPO = Path(__file__).resolve().parents[1]
BASE = ("You are an expert video-game analyst. You look carefully at every image you are given, frame by frame, and reason about what each "
        "one shows and how the frames connect in time before you answer. You answer with the requested JSON only.")
DEV = "Review the recording you are given and answer with the requested JSON. Do not run commands and do not read or write files."
LOOK = ("You are reviewing recordings of a player's own play. The folder you are in is read-only and holds the films as JPEG sheets, named in the question. You may open any of them "
        "by its name to look closer before you answer (a shell may not be available: open the images directly). Do not write files, do not use the network and do not look outside "
        "this folder. Answer with the requested JSON only.")  # 11-25: on this box the teacher's shell does not start; it opens an image of its folder by name (checked on one sheet)
SCHEMA = {"type": "object", "properties": {"rows": {"type": "array", "items": {"type": "object", "properties": {"row": {"type": "integer"}, "place": {"type": "string"}, "at": {"type": "integer"},
          "sure": {"type": "boolean"}}, "required": ["row", "place", "at", "sure"], "additionalProperties": False}}}, "required": ["rows"], "additionalProperties": False}
FILM = {"type": "object", "properties": {"rows": {"type": "array", "items": {"type": "object", "properties": {"row": {"type": "integer"}, "place": {"type": "string"}, "at": {"type": "integer"},
        "sure": {"type": "boolean"}, "play": {"type": "boolean"}}, "required": ["row", "place", "at", "sure", "play"], "additionalProperties": False}}, "ended": {"type": "string"},
        "why": {"type": "string"}, "missing": {"type": "string"}}, "required": ["rows", "ended", "why", "missing"], "additionalProperties": False}
FILM_ROWS, BEFORE, AFTER, STAY = 12, 660, 300, 600  # rows of a film (three to an image, four frames a row); ticks of a life it shows before the moment the life reached its furthest place, and after it
FIRST = ("beyond", "top", "far", "front", "confirm")  # the order pending moments are asked in: the top of the fleet's play first, the newest first within a kind
STAGES = {"type": "object", "properties": {"stages": {"type": "array", "items": {"type": "object", "properties": {"after": {"type": "string"}, "name": {"type": "string"}, "looks": {"type": "string"},
          "do": {"type": "string"}, "others": {"type": "string"}}, "required": ["after", "name", "looks", "do", "others"], "additionalProperties": False}}}, "required": ["stages"], "additionalProperties": False}
REFINE = {"type": "object", "properties": {"places": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "looks": {"type": "string"},
          "do": {"type": "string"}, "part": {"type": "integer"}}, "required": ["name", "looks", "do", "part"], "additionalProperties": False}}}, "required": ["places"], "additionalProperties": False}
REVIEW = {"type": "object", "properties": {"notes": {"type": "array", "items": {"type": "string"}}, "stall": {"type": "integer"}, "places": REFINE["properties"]["places"]},
          "required": ["notes", "stall", "places"], "additionalProperties": False}
KNOW = {"type": "object", "properties": {"places": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "looks": {"type": "string"}, "do": {"type": "string"}},
        "required": ["name", "looks", "do"], "additionalProperties": False}}, "not_the_way": {"type": "array", "items": {"type": "string"}}, "last_step": {"type": "string"}},
        "required": ["places", "not_the_way", "last_step"], "additionalProperties": False}
NEXT = {"type": "object", "properties": {"star_taken": {"type": "boolean"}, "taken": {"type": "string"}, "taken_course": {"type": "string"}, "already_held": {"type": "boolean"},
        "star": {"type": "string"}, "course": {"type": "string"}, "why": {"type": "string"}},
        "required": ["star_taken", "taken", "taken_course", "already_held", "star", "course", "why"], "additionalProperties": False}
STEP, FRAMES, KEEP, GAP, PER, ROWS = 20, 4, 10, 300, 3, 12
BAND = 3  # the frontier of the fleet's play: the places at most this far behind the furthest one its reading holds (films; snap's wonder moments)


@torch.no_grad()
def reader_dist(reader, toks, n_pl=PLACES - 1):
    """Read expected place (phi), kNN place-distribution entropy (ent), and argmax place strictly via kNN Reader
    (migrated completely off net.where so One-v6 can delete net.where cleanly)."""
    n_tok = len(toks)
    if n_tok == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
    if reader is None or len(reader) == 0 or reader.mem is None:
        ent0 = float(np.log(max(n_pl + 1, 2)))
        return np.zeros(n_tok, np.float32), np.full(n_tok, ent0, np.float32), np.zeros(n_tok, np.int64)
    k, rdev = min(reader.k, len(reader.at)), reader.dev
    place_idx = torch.arange(PLACES, device=rdev, dtype=torch.float32)
    mask_pl = torch.arange(PLACES, device=rdev) > n_pl
    phi_out, ent_out, arg_out = [], [], []
    for i in range(0, n_tok, 512):
        x = torch.as_tensor(toks[i:i + 512], device=rdev)
        q = reader.see(x)
        top = (q.to(reader.mem.dtype) @ reader.mem.T).float().topk(k, dim=1)
        p = torch.zeros(len(x), PLACES, device=rdev, dtype=torch.float32)
        p.scatter_add_(1, reader.at[top.indices], top.values.clamp(min=0.0) ** 8)
        p = p.masked_fill(mask_pl, 0.0)
        paused = reader.pause_prob_emb(q) > 0.75
        if paused.any():
            p[paused] = 0.0
            p[paused, 0] = 1.0
        s = p.sum(dim=1, keepdim=True)
        fallback = torch.zeros(1, PLACES, device=rdev, dtype=torch.float32)
        fallback[0, 0] = 1.0
        p = torch.where(s > 1e-9, p / s.clamp(min=1e-9), fallback)
        phi_out.append((p @ place_idx).cpu().numpy())
        ent_out.append((-(p * p.clamp(min=1e-9).log()).sum(-1)).cpu().numpy())
        arg_out.append(p.argmax(-1).cpu().numpy())
    return np.concatenate(phi_out).astype(np.float32), np.concatenate(ent_out).astype(np.float32), np.concatenate(arg_out).astype(np.int64)


@torch.no_grad()
def wonders(net, h, pad, P, T):
    """What the network's own model cannot agree on at each of a window's T trained ticks: the spread of its six guesses of how its state will have changed
    16 ticks on under the taped pads, and whether those ticks lie inside the window."""
    L, H = pad.shape[1], max(HORIZONS)
    rows = torch.arange(P, P + T, device=h.device)
    with torch.autocast(h.device.type, enabled=False):
        s = torch.tanh(net.roll_in(h[:, P:P + T].float())).flatten(0, 1)
        for i in range(H):
            s = net.roll(pad32(pad[:, (rows + i).clamp(max=L - 1)]).flatten(0, 1), s)
        return guessed(net, s).var(-2).mean(-1).view(-1, T), (rows + H <= L - 1)[None]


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
    notes = know.get("notes") or []
    return (" What a coach who has finished this game says of the way to this star (the coach's knowledge of the game, not the player's own findings). The places on the way, in order: " + places +
            " Not the way: " + " ".join(know["not_the_way"]) + " The last step: " + know["last_step"] +
            (" What watching this player's own play has shown so far (your notes from earlier reviews of it): " + " ".join(f"({i + 1}) {x}" for i, x in enumerate(notes)) if notes else ""))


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


def review_question(context, goal, seen, table, shown):
    told = " ".join(f"Life {i + 1}{' (the life before it, continued)' if d.get('after') else ''} (sheets {d['name']}-0.jpg to {d['name']}-{d['sheets'] - 1}.jpg): places by row " + ", ".join(f"{e['at']}" + ("" if e.get("sure", True) else "?") for e in d["rows"]) + f". Ended: {d['ended']} Why: {d['why']}" +
                    (f" Left out of the list: {d['missing']}" if d.get("missing") else "") for i, d in enumerate(seen))
    return (setting(context, goal) + coach(goal["know"]) + f" You have watched {len(seen)} lives of this player's own play as films, each a minute and a half around the furthest ground the life "
            f"reached, and placed each row by row (a ? marks a row you were not sure of). Your answers: {told} The player's recent runs, by the game's own senses and by the player's own place "
            f"reading (a place number in this table is that reading, a guess taught by your answers and not an outcome; deaths and stars are the game's own): {table} The {shown} images attached "
            "are the last sheets of those films, how each ended, in the order of the lives. The folder you are in holds every sheet of every film under the names given above, in time order: "
            "open the ones you need before you answer. Now three things. First, notes: what this player's play shows that anyone judging or "
            "coaching it later should know. At most eight short statements, each naming the place, what the play does there, in how many of the lives watched (as '5 of 12') and what should "
            "be done instead; only what the films show, not what the list already says. They replace your earlier notes, so keep an earlier note that still holds. Second, stall: the number "
            "of the place where these lives most often lose their ground. Third, places: only if the list describes the way from that place on too coarsely or wrongly to tell where on it a "
            "player is (a place that takes much longer than ten seconds of running to cross, or a bend, gap or landmark the films show and the list leaves out), rewrite that place, and the "
            "places after it as far as they need it, as stretches a running player crosses in about ten seconds: each named by what is seen beside and below it so that it can be recognised "
            "in a single frame of the player's own play (looks), with what to do there to get to the next one and what throws the player back (do), and the place of the list it is part of "
            "(part: its number; cover every place from the first you rewrite to the last, in order, each at least once). Keep a choice screen as one place. The player's place is read from one frame at a time: where places "
            "of the list look the same in a single frame and differ only by a count or by what happened before (the rounds of a fight, a thing done a second time), rewrite them as states "
            "one frame tells apart, in the order a successful try passes through them. If the list is fine as it is, answer places: []. Answer with JSON {\"notes\": [...], \"stall\": ..., \"places\": [{\"name\": ..., \"looks\": ..., \"do\": ..., "
            "\"part\": ...}, ...]}.")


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


def what_next(context, goal):
    return (setting(context, goal) + " The player's star counter has just risen. The image shows that moment of the player's own play: four frames in time order, one every two seconds. Say which star "
            "the player has just taken, by the name the game gives it (taken), and its course (taken_course); star_taken false and taken \"none\" when the frames do not show "
            "a star being taken; already_held true when it is one of the stars the player held before. Then, counting that star as held, say which star the player "
            "should go for next (star, by the name the game gives it, and course): the one that asks the least new ground and the fewest new skills beyond what getting the held stars has already "
            "taught (never one already held), and why. Answer with JSON {\"star_taken\": ..., \"taken\": ..., \"taken_course\": ..., \"already_held\": ..., \"star\": ..., "
            "\"course\": ..., \"why\": ...}.")


def question(context, goal, n, every=2.0, small=False):
    how, gap = seen_as(small, every)
    return (setting(context, goal) + coach(goal["know"]) + f" The images show {n} short stretches of the player's own play {how}, one per row, numbered at the left; the numbering "
            f"runs on from image to image. Each row is 4 frames in time order, one every {gap}, oldest on the left; the rows are unrelated moments, often of different lives. For every one say where "
            f"the player is at its end in a few words (place), and the number of the place in the coach's list where the player is at its end (at: 1 to {len(goal['know']['places'])}, or 0 when the player "
            "is at none of them, off the way; on a choice screen of the list, its number only while an option that leads to this goal is highlighted; on a pause or menu screen, where the "
            "player stands in the game behind it if that can be told, else 0 - a pause screen's overview of the level is not where the player is), and whether you are sure of that number "
            "(sure: false when the frames could as well be another place of the list, when the view is too close, too dark or turned away to tell, or when the number comes from the "
            "order of the list rather than from what is seen; an answer you are not sure of teaches nothing and is set aside). Answer with JSON {\"rows\": [{\"row\": ..., "
            "\"place\": ..., \"at\": ..., \"sure\": ...}, ...], one entry per stretch, by its number.")


def film_question(context, goal, rows, top, died, every=2.0, small=False, after=False):
    n = len(goal["know"]["places"])
    how, gap = seen_as(small, every)
    return (setting(context, goal) + coach(goal["know"]) + f" The images show ONE stretch of the player's own play in time order, {how}: rows 1 to {rows}, numbered at the "
            f"left, each row 4 frames about {gap} apart, oldest on the left, the rows following one another from image to image. Under every frame stand the seconds since the first one; "
            "moments where the picture stood still (a pause screen, a menu) are left out, so the clock can jump; a frame that shows a far overview of the whole level with the game's "
            "pause text is a pause screen that slipped through, not where the player is: judge its row by the row's other frames. " +
            (f"It follows directly on an earlier stretch of the same life, which is not shown here: the player's own place reading, a guess taught by your earlier answers and not a fact, had it at place {top} "
             "shortly before this stretch begins. " if after else
             "It is a minute and a half of one life around the furthest ground it "
             f"reached: the player's own place reading, a guess taught by your earlier answers and not a fact, had it reach place {top} about two thirds of the way through. ") +
            ("The player's own senses say no life was lost in this stretch or in the half minute after it. " if died is None else
             "The player's own senses say a life was lost in the last seconds shown. " if died <= 0 else f"The player's own senses say a life was lost {died:.0f} seconds after the last frame. ") +
            "Follow the player along the coach's list from row to row: a player moves along the way in order, so a row is usually at the place of the row before or at the next one on, and what "
            "was passed in earlier rows tells look-alike stretches apart. For every row say where the player is at its end in a few words (place), the number of that place in the coach's "
            f"list (at: 1 to {n}, or 0 when the player is at none of them, off the way) and whether you are sure of that number (sure: false when the frames could as well be another place "
            "of the list; an answer you are not sure of teaches nothing and is set aside), and whether the row's LAST frame is a picture of that place (play: false when "
            "that frame is a pause screen or its far overview, a menu or a fade: the row's place is then right for the row but that picture is not a picture of the place; a message box "
            "or a character's speech over the scene still shows the place, play: true). "
            "Then say how the stretch ended, from what the last rows show (ended: fell off the outer "
            "edge, was hit, turned back, stood still, went on ...), what the player did with the controller that lost the ground, if it lost any, and what a player should do there instead "
            "(why), and any part of the way seen in these frames that the coach's list leaves out or describes wrongly (missing; empty when there is none). Answer with JSON {\"rows\": "
            "[{\"row\": ..., \"place\": ..., \"at\": ..., \"sure\": ..., \"play\": ...}, ...], \"ended\": ..., \"why\": ..., \"missing\": ...}, one entry per row.")


def full(f):
    return cv2.resize(np.ascontiguousarray(f), (320, 240), interpolation=cv2.INTER_NEAREST if f.shape[1] >= 320 else cv2.INTER_CUBIC)


def seen_as(small, every):
    return ("from a small recording enlarged to the game's size, so fine detail is lost" if small else "at the game's full resolution"), f"{every:.0f} second{'s' * (round(every) != 1)}"


def film_sheet(rows, secs, first=1):
    """Rows of four native frames with the seconds since the film's first frame under each."""
    out = []
    for n, (fs, ts) in enumerate(zip(rows, secs, strict=True)):
        tiles = []
        for f, t in zip(fs, ts, strict=True):
            cap = np.zeros((18, 320, 3), np.uint8)
            cv2.putText(cap, f"{t:.0f} s", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            tiles += [np.concatenate([full(f), cap], 0), np.full((258, 6, 3), 255, np.uint8)]
        tag = np.zeros((258, 56, 3), np.uint8)
        text = str(first + n)
        cv2.putText(tag, text, (4, 134), cv2.FONT_HERSHEY_SIMPLEX, 1.4 if len(text) < 2 else 0.9, (255, 255, 255), 3 if len(text) < 2 else 2, cv2.LINE_AA)
        out.append(np.concatenate([tag] + tiles[:-1], 1))
    gap = np.full((10, out[0].shape[1], 3), 255, np.uint8)
    return np.concatenate(sum([[r, gap] for r in out], [])[:-1], 0)


def sheet(stretches, first=1):
    rows = []
    for n, fs in enumerate(stretches):
        tiles = [full(f) for f in fs]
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
    return load_net(path, dev)[0]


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


def shots_at(shots, body, ticks):
    """The archived frames of one body at these ticks (None where the archive holds none), each archive file opened once."""
    out, by = [None] * len(ticks), {}
    for i, t in enumerate(ticks):
        hit = [(t0, v) for t0, v in shots.items() if t0 <= t < t0 + v[3] * v[2] and (t - t0) % v[2] == 0]
        if hit:
            by.setdefault(hit[0][0], []).append((i, (t - hit[0][0]) // hit[0][1][2]))
    for t0, want in by.items():
        f, n, _, _ = shots[t0]
        with np.load(f) as z:
            jpg, off = z["jpg"], z["off"]
        for i, r in want:
            out[i] = np.asarray(Image.open(io.BytesIO(jpg[off[r * n + body]:off[r * n + body + 1]].tobytes())).convert("RGB"))
    return out


def frozen(tp, ticks, body):
    """Whether the picture stands still at each tick (a pause screen, a menu, a load): the change of the frame tokens into the tick and out of it, the smaller of
    the two, under half its median over the span. A pause that is toggled every second or two is not caught: each toggle changes the whole picture (11-25: on a
    chain hour about four frames in ten of a film still showed the pause's far overview; a tighter threshold dropped running frames instead)."""
    ticks = np.asarray(ticks, np.int64)
    lo = int(ticks.min()) - 1
    tok = tp.frames(np.arange(lo, int(ticks.max()) + 2) % tp.c, body).astype(np.float32)
    change = np.abs(tok[1:] - tok[:-1]).mean((1, 2, 3))
    moved = np.minimum(change[:-1], change[1:])
    return moved[ticks - lo - 1] < 0.5 * np.median(moved)


def players(run):
    out = []
    for actor in sorted(Path(run).glob("[AC][0-9]*")):
        found = sorted(glob.glob(str(Path(run) / "pool" / f"{actor.name}-*"))) or sorted(glob.glob(str(actor / "tapes" / f"{actor.name}-*")))
        if actor.is_dir() and found and os.path.exists(os.path.join(found[0], "rung.npy")) and os.path.exists(os.path.join(found[0], "tok.npy")):
            out.append((actor, found[0]))
    return out


def filed(store, goal):
    have, on = np.zeros(PLACES, np.int64), names_of(goal)
    for f in Path(store).glob("*.npz"):
        try:
            with np.load(f) as z:
                if str(z["goal"]) == goal["star"] and ("ladder" not in z.files or str(z["ladder"]) == on) and 0 <= int(z["at"]) < PLACES:
                    have[int(z["at"])] += 1
        except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
            continue
    return have


def lives(run, n, mass=200):
    """The lives of a run's learning bodies to watch: those that climbed to the frontier of the fleet's play in the ladder's own order, by the tapes' own fields
    (the place a body is at, its lives, its deaths): no telemetry. The frontier is the BAND places up to the furthest one the bodies' reading holds on at least
    `mass` moments (snap's top). The reading is a guess the teacher taught, and a body can sit for minutes under a stale one (11-25: the two lives that held the
    top longest were swimming in the castle moat and paused on the lawn), so a life is ranked by how many places it rose through, one after another, in the
    minute before it reached its furthest, and filmed around that moment: BEFORE ticks up to it and AFTER past it, or to its death if that came first."""
    tapes, high = [], []
    for actor, tape in players(run):
        tp, shots = Tape(tape), archive(actor)
        if not shots:
            continue
        rows = np.arange(tp.oldest + STEP * FRAMES, int(tp.t) - 1)
        rung, cut, lid = (np.asarray(getattr(tp, k))[rows % tp.c] for k in ("rung", "cut", "lid"))
        tapes.append((actor, tp, shots, rows, rung, cut, lid))
        high.append(rung[::STEP].ravel())
    high = np.concatenate(high) if high else np.zeros(0, np.int64)
    top = int(max([k for k in np.unique(high) if (high >= k).sum() >= mass] or [0]))
    out = []
    for actor, tp, shots, rows, rung, cut, lid in tapes:
        near = rung >= max(1, top - BAND)
        for b in np.flatnonzero(near.any(0)) if top > 0 else ():
            for life in np.unique(lid[near[:, b], b]):
                mine = np.flatnonzero(lid[:, b] == life)
                peak = int(rung[mine, b].max())
                reach, over = int(mine[np.argmax(rung[mine, b] == peak)]), int(mine[-1])
                way = rung[max(int(mine[0]), reach - BEFORE):reach + 1, b]
                climbed = len(np.unique(way[(way > 0) & (np.maximum.accumulate(way) == way)]))  # the places it stood at while never having been further
                dead = mine[cut[mine, b] & (mine >= reach) & (mine <= reach + 2 * AFTER)]  # a death is marked at its own tick; the life's number changes when it is sensed, later
                end = min(reach + AFTER, over, int(dead[0]) + 30) if len(dead) else min(reach + AFTER, over)
                ahead = np.arange(end + 1, min(over, end + STAY) + 1)
                left = np.flatnonzero((rung[ahead, b] < max(1, top - BAND)) | cut[ahead, b])
                on = end if not len(ahead) else int(ahead[left[0]]) - 1 if len(left) else int(ahead[-1])
                out.append({"actor": actor, "tp": tp, "shots": shots, "body": int(b), "life": int(life), "peak": peak, "climbed": climbed, "start": int(rows[max(int(mine[0]), reach - BEFORE)]),
                            "end": int(rows[end]), "reach": int(rows[reach]), "death": int(rows[dead[0]]) if len(dead) else None, "on": int(rows[on])})
    out.sort(key=lambda x: (-x["climbed"], -x["peak"], -x["reach"]))
    return out[:n], top


def film(life):
    """A life's film: its archived frames in time order with the standing pictures left out, the last FILM_ROWS rows of four; None when too little moves."""
    stride = next(iter(life["shots"].values()))[2]
    ticks = np.arange(-(-life["start"] // stride) * stride, life["end"] + 1, stride)
    ticks = ticks[(ticks - 1 >= life["tp"].oldest + 1) & (ticks + 1 < life["tp"].t)]
    if len(ticks) < FRAMES:
        return None
    ticks = ticks[~frozen(life["tp"], ticks, life["body"])]
    got = shots_at(life["shots"], life["body"], ticks)
    keep = [(int(t), f) for t, f in zip(ticks, got, strict=True) if f is not None][-FILM_ROWS * FRAMES:]
    keep = keep[len(keep) % FRAMES:]
    if len(keep) < 2 * FRAMES:
        return None
    rows = [keep[i:i + FRAMES] for i in range(0, len(keep), FRAMES)]
    return {"ticks": [[t for t, _ in r] for r in rows], "frames": [[f for _, f in r] for r in rows], "secs": [[(t - keep[0][0]) / 10.0 for t, _ in r] for r in rows]}


def films(a):
    """The teacher watches the lives that held the furthest place of a finished run, each as a film in time order, and places them row by row (a row it is sure
    of, whose last frame shows the player in play, is filed for the place reader, as ask files a moment), says how each ended and what the play did wrong there, and what the coach's list leaves out. A
    single moment cannot be placed on a long climb whose stretches differ only by their order, and half of such moments show a pause screen (11-25: 6 of 12 moments
    at the top came back unsure, all of them on the mountain road); a life in order can. The answers are kept in the store's films/ for the debrief.
    --dry 1 writes the films and asks nothing."""
    from couch.agent.s2 import S2, Relay
    run, store = Path(a.run), Path(a.store)
    goal = json.load(open(store / "goal.json"))
    cfg, out = load(a.game)["teach"], store / "films"
    out.mkdir(parents=True, exist_ok=True)
    past = getattr(a, "past", 0)
    picked, top = lives(run, 100000 if past else 4 * a.lives, a.mass)
    asked = json.load(open(out / "ends.json")) if (out / "ends.json").exists() else {}
    if past:
        picked = [x for x in picked if x["peak"] >= top - 1][:16 * a.lives]
    todo, watched, n = [], 0, len(goal["know"]["places"])
    for life in picked:
        name = f"{run.name}-{life['actor'].name}-{life['body']}-{life['reach']}"
        if (not past and watched >= a.lives) or (out / f"{name}.json").exists() or name in asked:
            continue
        stride = next(iter(life["shots"].values()))[2]
        later = life["on"] - life["end"] >= 2 * FRAMES * stride
        for part, lf in [(name, life)] + [(name + "-on", life | {"start": life["end"] + 1, "end": life["on"], "after": True})] * later:
            fm = film(lf)
            if fm is None:
                break
            lf = lf | {"small": fm["frames"][0][0].shape[1] < 320, "every": stride / 10.0, "whole": name}
            imgs = [film_sheet(fm["frames"][i:i + PER], fm["secs"][i:i + PER], first=i + 1) for i in range(0, len(fm["frames"]), PER)]
            for k, im in enumerate(imgs):
                cv2.imwrite(str(out / f"{part}-{k}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            todo.append((part, lf, fm, imgs))
        watched += bool(todo) and todo[-1][1]["whole"] == name
    if not todo:
        raise SystemExit("no life to watch")
    print(json.dumps({"top": top, "lives": watched, "films": len(todo), "rows": sum(len(x[2]["ticks"]) for x in todo), "peak": [x[1]["peak"] for x in todo], "climbed": [x[1]["climbed"] for x in todo]}), flush=True)
    if getattr(a, "dry", 0):
        return
    relay = a.model.startswith("relay:")
    s2 = Relay(a.model[6:], log=str(store / "s2.jsonl")) if relay else S2(model=a.model, effort=a.know, base=BASE, instructions=DEV, log=str(store / "s2.jsonl"), timeout=900, workers=4, max_weekly=a.max_weekly)
    ends = None
    try:
        if getattr(a, "past", 0):
            parts = [todo[i:i + 3 * ROWS] for i in range(0, len(todo), 3 * ROWS)]
            got = [s2.ask(question(cfg["context"], goal, len(part), min(x[1]["every"] for x in part), any(x[1]["small"] for x in part)),
                          [sheet([x[2]["frames"][-1] for x in part[i:i + PER]], first=i + 1) for i in range(0, len(part), PER)], schema=SCHEMA, key=f"ends-{run.name}-{part[0][0]}", scale=1, timeout=900) for part in parts]
            got = [f.result() for f in got]
            if not all(got):
                raise SystemExit(json.dumps({"asked_where_films_end": len(todo), "answered": sum(1 for x in got if x)}))
            ends = {part[int(e["row"]) - 1][0]: int(e["at"]) for part, ans in zip(parts, got, strict=True) for e in ans.get("rows", []) if 1 <= int(e["row"]) <= len(part) and 0 <= int(e["at"]) <= n}
            have = filed(store, goal)
            (out / "ends.tmp").write_text(json.dumps(asked | {x[1]["whole"]: max(ends.get(y[0], 0) for y in todo if y[1]["whole"] == x[1]["whole"]) for x in todo}))
            os.replace(out / "ends.tmp", out / "ends.json")
            new = {x[1]["whole"] for x in todo if ends.get(x[0], 0) > 0 and have[ends[x[0]]] < max(NAMED, a.past)}
            todo = [x for x in todo if x[1]["whole"] in new]
        jobs = [(x, s2.ask(film_question(cfg["context"], goal, len(x[2]["ticks"]), x[1]["peak"], None if x[1]["death"] is None else (x[1]["death"] - x[2]["ticks"][-1][-1]) / 10.0, x[1]["every"], x[1]["small"],
                                         x[1].get("after", False)), x[3], schema=FILM, key=f"film-{x[0]}", scale=1, timeout=900)) for x in todo]
        answers = [(x, f.result()) for x, f in jobs]
        for _ in range(3 if past else 0):
            more = []
            for whole in dict.fromkeys(x[1]["whole"] for x, _ in answers):
                films_of = [z for z in answers if z[0][1]["whole"] == whole]
                (name, lf, fm, imgs), ans = films_of[-1]
                rows = [e for e in (ans or {}).get("rows", []) if e.get("sure", True) and 1 <= int(e["row"]) <= len(fm["ticks"]) and 0 <= int(e["at"]) <= n]
                if not rows or int(rows[-1]["at"]) <= 0 or have[int(rows[-1]["at"])] >= max(NAMED, past):
                    continue
                start, tp = fm["ticks"][-1][-1] + 1, lf["tp"]
                ahead = np.arange(start, min(start + STAY, int(tp.t) - 2))
                same = np.asarray(tp.lid)[ahead % tp.c, lf["body"]] == lf["life"]
                on = lf | {"start": start, "end": start + int(same.argmin() if not same.all() else len(same)) - 1, "after": True, "peak": int(rows[-1]["at"])}
                nxt = film(on) if on["end"] - start >= 2 * FRAMES * int(on["every"] * 10) else None
                if nxt is None:
                    continue
                part = whole + ("-on" if len(films_of) == 1 else f"-on{len(films_of)}")
                sheets = [film_sheet(nxt["frames"][i:i + PER], nxt["secs"][i:i + PER], first=i + 1) for i in range(0, len(nxt["frames"]), PER)]
                for k, im in enumerate(sheets):
                    cv2.imwrite(str(out / f"{part}-{k}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
                more.append(((part, on, nxt, sheets), s2.ask(film_question(cfg["context"], goal, len(nxt["ticks"]), on["peak"], None, on["every"], on["small"], True), sheets, schema=FILM, key=f"film-{part}", scale=1, timeout=900)))
            if not more:
                break
            answers += [(x, f.result()) for x, f in more]
        if relay and todo and not any(ans for _, ans in answers):
            raise SystemExit(json.dumps({"relay": a.model[6:], "asked": len(answers)}))
        row = {"time": time.strftime("%F %T"), "films": len(answers), "calls": len(answers) + (0 if ends is None else -(-len(ends) // (3 * ROWS))), "tokens": int(s2.tokens), "weekly_meter_percent": s2.meter()} | ({} if ends is None else {"ends": ends})
    finally:
        s2.close()
    placed, aside, known, pairs = 0, 0, 0, []
    reader = Reader(store, torch.device("cpu"))
    reader.scan()
    if len(reader) == 0:
        reader = None
    with locked(store):
        stale, have = ladder_of(json.load(open(store / "goal.json"))) != ladder_of(goal), filed(store, goal)
        for (name, life, fm, imgs), ans in answers:
            if not ans or stale:
                continue
            tp, b = life["tp"], life["body"]
            for e in ans.get("rows", []):
                if not 1 <= int(e["row"]) <= len(fm["ticks"]) or not 0 <= int(e["at"]) <= n:
                    continue
                if not e.get("sure", True) or not e.get("play", True):
                    aside += 1
                    continue
                if life["small"] and have[int(e["at"])] >= NAMED:
                    known += 1
                    continue
                t = fm["ticks"][int(e["row"]) - 1][-1]
                span = np.arange(t - KEEP + 1, t + 1)
                if span[0] <= tp.oldest or not np.asarray(tp.lit)[span % tp.c, b].all():
                    continue
                tok = tp.frames(span % tp.c, b)
                save(store / f"film-{name}-{t}.npz", tok=tok, at=np.int16(e["at"]), goal=goal["star"], ladder=names_of(goal), place=e["place"], run=str(run),
                     actor=life["actor"].name, body=b, t=t, kind="film")
                placed += 1
                if reader is not None:
                    _, _, arg_r = reader_dist(reader, tok[-1:], n)
                    pairs.append((int(arg_r[0]), int(e["at"])))
            (out / f"{name}.json").write_text(json.dumps({"run": str(run), "actor": life["actor"].name, "body": b, "life": life["life"], "top": top, "peak": life["peak"], "climbed": life["climbed"], "death_tick": life["death"],
                                                          "ladder": names_of(goal), "ticks": fm["ticks"], "rows": ans.get("rows", []), "ended": ans.get("ended", ""), "why": ans.get("why", ""),
                                                          "missing": ans.get("missing", ""), "small": bool(life["small"]), "after": bool(life.get("after", False))}, indent=1))
        agreed(store, goal, pairs)
    row |= {"placed": placed, "set_aside_unsure": aside, "small_frames_at_places_already_read": known, "stale": stale, "answered": sum(1 for _, x in answers if x),
            "reader_agreed": [sum(1 for r, at in pairs if abs(at - r) <= 1 and (at > 0) == (r > 0)), len(pairs)]}
    with open(store / "rounds.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


@torch.no_grad()
def snap(a):
    run, out, dev, rng = Path(a.run), Path(a.store) / "pending", torch.device(a.device), np.random.default_rng(a.seed)
    out.mkdir(parents=True, exist_ok=True)
    net_path = Path(a.net) if a.net else (run / "pool" / "policy.pt")
    net = read_net(net_path, dev) if (a.windows > 0 and net_path.exists()) else None
    reader = Reader(a.store, dev)
    reader.scan()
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
    aim_s = Path(a.store) / "goal.json"
    n_pl = len(json.load(open(aim_s))["know"]["places"]) if aim_s.exists() else PLACES - 1
    phi, ent, argmax = reader_dist(reader, toks, n_pl)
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
    for j in range(0, a.windows if net is not None else 0, 8):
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
        deep = (top > 0) & (rung >= top - BAND)  # the body's frontier on the goal's ladder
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
    # the asks fall as the reader learns: a moment is worth asking about as often as the reader has been wrong where it now reads (its record against the teacher on
    # frames it had not been taught, agree.json); a kind's share of the round shrinks with its moments' worth, and within a kind the moments are thinned by it
    aim = Path(a.store) / "goal.json"
    rate = agreed(a.store, json.load(open(aim))) if aim.exists() else np.zeros(PLACES)
    need = np.where(argmax >= 0, np.clip(1.0 - rate[np.clip(argmax, 0, PLACES - 1)], 0.1, 1.0), 1.0)
    worth = rng.random(len(need)) < need
    asks = {}

    def some(order, base, kind, thin=True):
        order = [i for i in order]
        asks[kind] = [base, share(need, order, base) if thin else base * bool(order)]
        take([i for i in order if worth[i] or not thin], asks[kind][1], kind)

    if rest:
        some([n0 + i for i in rng.permutation(len(screens))], a.screen, "screen", thin=False)
    top = max([k for k in np.unique(high) if (high >= k).sum() >= a.mass] or [0])
    some([i for i in rng.permutation(n0) if high[i] >= top and top > 0], a.n // 3, "top")
    some([i for i in rng.permutation(n0) if high[i] >= top and top > 0 and argmax[i] == 0], a.n // 6, "beyond", thin=False)  # past the furthest place the reader knows: it reads nothing there yet
    some([i for i in rng.permutation(n0) if front[i]], a.n // 6, "front")
    if rest:
        some([i for i in rng.permutation(n0) if argmax[i] > 0], a.n // 3, "even")
        some(np.argsort(-awe)[:int(np.isfinite(awe).sum())], a.n // 6, "wonder")
    some(np.argsort(-phi[:n0]), a.far, "far")
    if rest:
        some(np.argsort(-ent[:n0]), a.unsure + a.n - 2 * (a.n // 3) - 2 * (a.n // 6), "unsure")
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
    print(json.dumps({"candidates": len(cands), "pending": made, "edge": float(edge), "front": int(front.sum()), "top": int(top), "screens": len(screens), "kinds": {k: sum(x == k for _, x in picked) for k in ("screen", "top", "beyond", "front", "wonder", "far", "unsure", "even")},
                      "asked_of_full": [sum(v[1] for v in asks.values()), sum(v[0] for v in asks.values())]}))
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
    placed, aside, n, read, pairs = 0, 0, len(goal["know"]["places"]), {}, []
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
                            pairs.append((int(z["read"]), int(e["at"])))
                            hit = read.setdefault(str(int(z["read"])), [0, 0])
                            hit[0], hit[1] = hit[0] + (abs(int(e["at"]) - int(z["read"])) <= 1 and (int(e["at"]) > 0) == (int(z["read"]) > 0)), hit[1] + 1
                if not e.get("sure", True):
                    src.rename(store / "unsure" / src.name)
                else:
                    src.unlink()
        agreed(store, goal, pairs)
    row |= {"placed": placed, "set_aside_unsure": aside, "stale": stale, "reader_agreed": read}
    with open(store / "rounds.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def agreed(store, goal, pairs=()):
    """The place reader's record against the teacher, by the place the reader read (kept by place name, so it survives a renumbering): pairs are (what the reader
    read on a frame it had never been taught, where the teacher then placed it, sure). Returns for every place number the share of its readings the teacher
    agreed with within one place, counted as if two more had been asked and missed, so a place never asked about counts as never confirmed."""
    f, names = Path(store) / "agree.json", ["off the way"] + [p["name"] for p in goal["know"]["places"]]
    rec = json.load(open(f)) if f.exists() else {}
    for read, at in pairs:
        if 0 <= read < len(names):
            hit = rec.setdefault(names[read], [0, 0])
            hit[0], hit[1] = hit[0] + int(abs(at - read) <= 1 and (at > 0) == (read > 0)), hit[1] + 1
    if pairs:
        f.with_suffix(".tmp").write_text(json.dumps(rec, indent=1))
        os.replace(f.with_suffix(".tmp"), f)
    return np.array([rec.get(n, [0, 0])[0] / (rec.get(n, [0, 0])[1] + 2) for n in names] + [0.0] * (PLACES - len(names)))


def share(need, order, base):
    """How many of a kind's `base` moments to ask about: in proportion to how much its moments (the first of them, in the order they would be taken) are worth asking."""
    return 0 if not len(order) or base <= 0 else max(1, int(round(base * float(np.asarray(need)[np.asarray(order[:max(8 * base, 64)])].mean()))))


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
    """Evaluate the non-parametric kNN Reader on a deterministic held-out 10% split of the store (no net.where).
    When --ckpt and --out are provided, stamps the store's ladder onto the checkpoint."""
    dev = torch.device(a.device)
    places = Places(a.store)
    places.scan()
    names = sorted(f.name for f in Path(a.store).glob("*.npz") if f.name in places.known)
    held = {f for f in names if zlib.crc32(f.rsplit("-", 1)[0].encode()) % 10 == 0}
    test = Places(a.store)
    test.goal, test.known = places.goal, set(names) - held
    test.scan()
    reader = Reader(a.store, dev)
    reader.goal, reader.known = places.goal, set(held)
    reader.scan()
    aim_s = Path(a.store) / "goal.json"
    n_pl = len(json.load(open(aim_s))["know"]["places"]) if aim_s.exists() else PLACES - 1
    at = np.concatenate(test.at) if test.at else np.zeros(0, np.int64)
    tok = np.concatenate(test.tok) if test.tok else np.zeros((0, 15, 20, 64), np.int8)
    _, _, got = reader_dist(reader, tok, n_pl)
    by = {int(k): f"{int((got[at == k] == k).sum())}/{int((at == k).sum())}" for k in np.unique(at)}
    if a.ckpt and a.out:
        s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        s["ladder"] = places.goal
        publish(s, a.out)
    print(json.dumps({"reader_frames": len(reader), "held_out_frames": len(at), "held_out_right": round(float((got == at).mean()), 3) if len(at) else 0.0,
                      "by_place": by, "false_high_2": round(float((got >= at + 2).mean()), 3) if len(at) else 0.0}))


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
                sure = bool(e.get("sure", True))  # a clip is rehearsed on the teacher's place as before; only a place it is sure of is filed for the reader
                ok = at >= max(1, claimed - (0 if choice(places, claimed) else 1))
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


def in_force(store, when):
    """The goal whose ladder was the store's at a time: the copy kept at the first change after it (goal-MMDDHHMMSS.json), else the present goal."""
    later = []
    for f in Path(store).glob("goal-[0-9]*.json"):
        try:
            at = time.mktime(time.strptime(time.strftime("%Y") + f.stem[5:], "%Y%m%d%H%M%S"))
        except ValueError:
            continue
        if at > when:
            later.append((at, f))
    return json.load(open(min(later)[1] if later else Path(store) / "goal.json"))


def results(runs, store):
    """A line for each finished run, by the agent's own senses only: body-hours, deaths and objective rises, and how far the bodies' own place reading got (the
    last places any body reached, with the share of bodies that got at least that far), on the ladder in force when the run ended."""
    lines = []
    for run in runs:
        far, hours, deaths, stars, when = np.zeros(1), 0.0, 0, 0, 0.0
        for actor in sorted(Path(run).glob("A[0-9]*")):
            rows = [json.loads(x) for x in open(actor / "log.jsonl")] if (actor / "log.jsonl").exists() else []
            if not rows:
                continue
            f = np.asarray(rows[-1].get("furthest", [0]), np.float64)
            far = np.pad(far, (0, max(0, len(f) - len(far)))) + np.pad(f, (0, max(0, len(far) - len(f))))
            hours, deaths, when = hours + float(rows[-1].get("body_hours", 0)), deaths + sum(int(r.get("deaths", 0)) for r in rows), max(when, (actor / "log.jsonl").stat().st_mtime)
            stars += sum(1 for x in open(actor / "events.jsonl") if '"objective"' in x) if (actor / "events.jsonl").exists() else 0
        if hours <= 0:
            continue
        names = [p["name"] for p in in_force(store, when)["know"]["places"]]
        reached = np.cumsum(far[::-1])[::-1] / max(far.sum(), 1)
        tops = [k for k in range(len(far) - 1, 0, -1) if far[k] > 0][:4]
        lines.append(f"{Path(run).name}: a list of {len(names)} places; {int(far.sum())} bodies, {hours:.0f} body-hours, {deaths / hours:.1f} deaths a body-hour, {stars} stars; furthest place read: " +
                     "; ".join(f"{k} ({names[k - 1] if k <= len(names) else '?'}) or further by {reached[k]:.0%} of bodies" for k in tops) + ".")
    return " ".join(lines) or "none finished yet."


def debrief(a):
    """Between legs: the teacher reviews a finished run. It first watches the run's frontier lives as films (coach.py films, if not done), then reviews them
    together, with the folder of films open to it: it writes notes on what this player's play shows (they stand before every later question from now on; they do
    not change the ladder), says where the lives lose their ground, and, where the list is too coarse or wrong there, rewrites it. A rewritten ladder is only
    staged (staged.json) when it adds places: that changes every place number after them, so it lands with coach.py land when no learner or control is playing on
    the old numbers. The same places in better words move no number and hold at once.
    11-25: the blind rewrite this replaces saw no frame, and installed its ladder under a running learner."""
    from couch.agent.s2 import S2
    run, store = Path(a.run), Path(a.store)
    cfg = load(a.game)["teach"]
    if not list((store / "films").glob(f"{run.name}-*.json")):
        films(a)
    goal = json.load(open(store / "goal.json"))
    seen = []
    for f in sorted((store / "films").glob(f"{run.name}-*.json")):
        d = json.load(open(f))
        if d.get("ladder") == names_of(goal) and d.get("rows"):
            seen.append(d | {"name": f.stem})
    if not seen:
        raise SystemExit("no film of this run on the present ladder")
    folder = store / "debriefs" / f"{run.name}-{time.strftime('%m%d%H%M%S')}"
    folder.mkdir(parents=True)
    last = []
    for d in seen:
        sheets = sorted((store / "films").glob(f"{d['name']}-[0-9]*.jpg"))
        for g in sheets:
            (folder / g.name).write_bytes(g.read_bytes())
        last, d["sheets"] = last + sheets[-1:], len(sheets)
    legs = [Path(x) for x in getattr(a, "legs", None) or sorted(run.parent.glob("leg*"), key=lambda x: x.stat().st_mtime)[-6:] if Path(x).is_dir()]
    table = results(legs if run in legs else legs + [run], store)
    (folder / "lives.json").write_text(json.dumps([{k: d[k] for k in ("name", "peak", "rows", "ended", "why", "missing")} for d in seen], indent=1))
    (folder / "results.txt").write_text(table + "\n")
    s2 = S2(model=a.model, effort=a.review, base=BASE, instructions=LOOK, log=str(store / "s2.jsonl"), timeout=1800, workers=1, max_weekly=a.max_weekly)
    try:
        tid = s2.thread(instructions=LOOK, cwd=folder.resolve())
        ans = s2.ask(review_question(cfg["context"], goal, seen, table, len(last[:12])), last[:12], thread=tid, schema=REVIEW, key="debrief", effort=a.review, scale=1, timeout=1800).result()
        row = {"time": time.strftime("%F %T"), "debrief": run.name, "lives": len(seen), "answer": ans, "tokens": int(s2.tokens), "weekly_meter_percent": s2.meter(), "folder": str(folder)}
    finally:
        s2.close()
    with open(store / "rounds.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    if not ans:
        raise SystemExit("the teacher did not answer the review")
    staged = None
    with locked(store):
        now = json.load(open(store / "goal.json"))
        if ladder_of(now) != ladder_of(goal):
            raise SystemExit("the goal or its ladder changed while the teacher answered; run the debrief again")
        now["know"] = now["know"] | {"notes": [str(x) for x in ans.get("notes", [])][:8]}
        reworded = []
        if ans.get("places"):
            parts = [int(x["part"]) for x in ans["places"]]
            new, was = refined(now["know"], min(parts), ans["places"], max(parts))
            if was == list(range(len(was))):  # the same places in better words: no number moves, so it holds from now on (the frames placed there keep their places)
                (store / f"goal-{time.strftime('%m%d%H%M%S')}.json").write_text(json.dumps(now, indent=1))
                now["know"], reworded = now["know"] | {"places": new}, sorted(set(parts))
            else:
                staged = {"time": time.strftime("%F %T"), "from": run.name, "star": now["star"], "ladder": names_of(now), "top": min(parts), "upto": max(parts), "places": new, "was": was}
                (store / "staged.json").write_text(json.dumps(staged, indent=1))
        (store / "goal.tmp").write_text(json.dumps(now, indent=1))
        os.replace(store / "goal.tmp", store / "goal.json")
    print(json.dumps({"lives": len(seen), "notes": len(now["know"]["notes"]), "stall": ans.get("stall"), "reworded": reworded,
                      "staged": None if staged is None else {"places": [p["name"] for p in staged["places"]], "was": staged["was"]}, "tokens": row["tokens"], "folder": str(folder)}), flush=True)


def land(a):
    """Apply the ladder the debrief staged, by hand, when nothing plays on the old numbers (between legs): the store is renumbered and nothing else. The frames
    placed on a place that was split stay at the first of its finer places (within one place of right), so no place that could be read becomes unreadable; the
    new finer places are taught by the next films, which also re-place what they watch. Afterwards every network that plays on (the next leg's start, a
    reference, a control) is carried over with coach.py shift, or check refuses it. Not yet run on a real split (11-25); sending a split place's frames back to
    the teacher as single moments would have emptied it: on a long climb they mostly come back unsure."""
    store = Path(a.store)
    if not (store / "staged.json").exists():
        raise SystemExit("no ladder is staged")
    st = json.load(open(store / "staged.json"))
    with locked(store):
        goal = json.load(open(store / "goal.json"))
        if goal["star"] != st["star"] or names_of(goal) != st["ladder"] or (store / "relabel.json").exists():
            raise SystemExit("the goal or its ladder changed since this ladder was staged: run the debrief again")
        moved = relabel(store, goal, st["places"], st["was"])
        now = json.load(open(store / "goal.json"))
        now["refined"] = sorted(set(map(str, now.get("refined", []))) | {goal["know"]["places"][k - 1]["name"] for k in range(st["top"], st["upto"] + 1)})
        (store / "goal.tmp").write_text(json.dumps(now, indent=1))
        os.replace(store / "goal.tmp", store / "goal.json")
        (store / "staged.json").rename(store / f"staged-{time.strftime('%m%d%H%M%S')}.json")
    print(json.dumps({"places": [p["name"] for p in st["places"]], "was": st["was"], "relabelled": moved, "new_places_unread_until_films_place_them": [p["name"] for p, o in zip(st["places"], st["was"][1:], strict=True) if o == 0],
                      "then": "coach.py shift --ckpt NET --out NET2 for every network that plays on (check tells)"}), flush=True)


def shift(a):
    """Carry a network's place reading and its per-place counts (steps on, ticks of play) over to the renumbered ladder (a new place starts unread until the store teaches it). Only a network on the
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
    if isinstance(s.get("net"), dict) and "where.eye.9.weight" in s["net"] and "where.eye.9.bias" in s["net"]:
        s["net"]["where.eye.9.weight"], s["net"]["where.eye.9.bias"] = renumber(s["net"]["where.eye.9.weight"], s["net"]["where.eye.9.bias"], was)
    for counts in ("stepped", "seen"):  # every per-place count the learner keeps, as its follow() carries them (the stamp below keeps follow from firing again)
        if counts in s:
            st = np.asarray(s[counts])
            s[counts] = np.array([st[o] if o > 0 or j == 0 else 0 for j, o in enumerate(was)] + [0] * (len(st) - len(was)), st.dtype)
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
        waits = len(list((Path(a.store) / "pending").glob("*.npz")))
        if full:
            print(json.dumps({"capped": meter, "cap": a.max_weekly, "kept": "the top of the fleet's play only" if waits < a.n else "nothing more", "pending": waits}), flush=True)
        for step in (((snap,) if waits < a.n else ()) if full else (progress, confirm, snap, ask)):  # a round's worth already waits: single moments age, and films place the frontier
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


ADVISE = {"type": "object", "properties": {"rows": {"type": "array", "items": {"type": "object", "properties": {
    "row": {"type": "integer"}, "useful": {"type": "boolean"},
    "stick": {"type": "string", "enum": ["none", "up", "up_right", "right", "down_right", "down", "down_left", "left", "up_left", "center"]},
    "buttons": {"type": "array", "items": {"type": "string"}},
    "hold_longer": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["row", "useful", "stick", "buttons", "hold_longer", "reason"], "additionalProperties": False}}},
    "required": ["rows"], "additionalProperties": False}

_DIRS = {"up": (0.0, 1.0), "up_right": (0.7071, 0.7071), "right": (1.0, 0.0), "down_right": (0.7071, -0.7071),
         "down": (0.0, -1.0), "down_left": (-0.7071, -0.7071), "left": (-1.0, 0.0), "up_left": (-0.7071, 0.7071)}


def hint_bias(stick, buttons, hold_longer, all_buttons, action_buttons, stick_gain=4.0, btn_gain=4.5):
    """Turn qualitative teacher control advice into a smooth [NA+1] exploration logit bias (only action_buttons, never meta buttons)."""
    b = np.zeros(NA + 1, np.float32)
    if stick == "center":
        b[STILL] = stick_gain
    elif stick in _DIRS:
        tx, ty = _DIRS[stick]
        for c in range(STICK):
            if c == STILL:
                continue
            dx, dy, mag = stick_dir(c)
            dot = dx * tx + dy * ty
            if dot > 0.5:
                b[c] = stick_gain * (dot ** 2) * (1.0 if mag == 2 else 0.6)
            elif dot < -0.3:
                b[c] = -0.5 * stick_gain * abs(dot)
    allowed = set(action_buttons)
    for name in buttons:
        name = str(name).strip().upper()
        if name in allowed and name in all_buttons:
            b[STICK + list(all_buttons).index(name)] = btn_gain
    if hold_longer:
        b[NA] = -1.0
    return b


def advise_question(context, goal, n, action_buttons):
    btns = ", ".join(action_buttons)
    return (setting(context, goal) + coach(goal["know"]) +
            f" The images show {n} frontier moments of this player's own play, one per row, numbered at the left. Each row is 4 frames in time order, 2 seconds apart, oldest on the left. "
            "For each row, look carefully at the LAST frame (rightmost) and what the player is trying to do or stuck on. Give a coarse exploration hint to help a learning player discover the right "
            "next physical maneuver from that exact camera view (the trained agent will learn from its own outcomes and later play without hints): "
            "useful (true only if the last frame shows a clear gameplay situation—NOT a pause screen, menu, or fade—where a specific controller action clearly helps progress or combat), "
            "stick (direction to push the control stick relative to the screen at the last frame: up, up_right, right, down_right, down, down_left, left, up_left, center, or none), "
            f"buttons (list of action buttons to press among [{btns}], or [] if none; e.g. jump, punch/grab/throw, crouch/ground-pound, or advance dialogue; NEVER pause/camera buttons), "
            "hold_longer (true if the player should hold the stick steady instead of jittering), and reason (one short sentence). "
            "Answer with JSON {\"rows\": [{\"row\": ..., \"useful\": ..., \"stick\": ..., \"buttons\": [...], \"hold_longer\": ..., \"reason\": ...}, ...]}.")


def advise(a):
    """Show frontier moments from a run's own tapes (no telemetry) to the teacher and write visual exploration hints into --hints-dir."""
    from couch.agent.s2 import S2
    run, store, out = Path(a.run), Path(a.store), Path(a.hints_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "preview").mkdir(exist_ok=True)
    goal = json.load(open(store / "goal.json"))
    cfg = load(a.game)
    game = adapter.game(a.game)
    action_buttons = cfg.get("action_buttons", list(game.BUTTONS))
    reader = Reader(store, torch.device(a.device))
    reader.scan()
    want_places = {int(x) for x in a.target_places.split(",") if x.strip()} if a.target_places else set()
    cands = []
    for actor, tape_path in players(run):
        tp, shots = Tape(tape_path), archive(actor)
        if not shots:
            continue
        stride = next(iter(shots.values()))[2]
        lo = max(tp.oldest + STEP * FRAMES, min(shots))
        hi = min(int(tp.t) - 1, max(t0 + v[3] * v[2] for t0, v in shots.items()) - 1)
        if hi <= lo:
            continue
        ticks = np.arange(-(-lo // stride) * stride, hi, stride)
        lit = np.asarray(tp.lit)[ticks % tp.c]
        cut = np.asarray(tp.cut)[ticks % tp.c]
        # Re-read archived ticks with the clean kNN Reader (no telemetry) so stale taped rungs never miss summit moments
        rung = np.asarray(tp.rung)[ticks % tp.c].copy()
        if len(reader) > 0:
            for ti, t in enumerate(ticks):
                active_b = np.flatnonzero(lit[ti] & ~cut[ti])
                if not len(active_b):
                    continue
                tks = np.asarray(tp.tok[int(t) % tp.c, active_b])
                soft, off, _, paused = reader.read(torch.as_tensor(tks), return_paused=True)
                ok_m = (~paused.cpu().numpy()) & (off.cpu().numpy() < 0.5)
                rung[ti, active_b] = np.where(ok_m, np.rint(soft.cpu().numpy()).astype(np.int8), 0)
        if not want_places:
            high_vals = rung[lit & (rung > 0)]
            top = int(np.quantile(high_vals, 0.99)) if len(high_vals) else 0
            want = set(range(max(1, top - 6), top + 4))
        else:
            want = want_places
        for ti, t in enumerate(ticks):
            for b in np.flatnonzero(lit[ti] & ~cut[ti] & np.isin(rung[ti], list(want))):
                cands.append((int(rung[ti, b]), actor, tp, shots, int(b), int(t)))
    if not cands:
        raise SystemExit("no frontier candidate moments found for advise")
    rng = np.random.default_rng(a.seed)
    by_place = {}
    for c in cands:
        by_place.setdefault(c[0], []).append(c)
    picked, embs = [], []
    per_place = max(2, a.n // max(len(by_place), 1))
    for pl in sorted(by_place, reverse=True):
        pool_pl = by_place[pl]
        order = rng.permutation(len(pool_pl))
        got_pl = 0
        for idx in order:
            if got_pl >= per_place or len(picked) >= a.n:
                break
            _, actor, tp, shots, b, t = pool_pl[idx]
            tk = tp.frames([t % tp.c], b)
            emb = Reader.see(torch.as_tensor(tk).to(a.device))
            if reader.pause_prob_emb(emb)[0] > 0.5:
                continue
            emb_cpu = emb[0].cpu()
            if embs and float((torch.stack(embs) @ emb_cpu).max()) > 0.88:
                continue
            fs = frames(shots, b, [t - STEP * j for j in range(FRAMES - 1, -1, -1)])
            if fs is None:
                continue
            embs.append(emb_cpu)
            picked.append((pl, actor, tp, b, t, tk, fs))
            got_pl += 1
    if not picked:
        raise SystemExit("no clean unpaused frontier frames found for advise")
    s2 = S2(model=a.model, effort=a.effort, base=BASE, instructions=DEV, log=str(out / "s2.jsonl"), timeout=900, workers=4, max_weekly=a.max_weekly)
    jobs = []
    for i in range(0, len(picked), ROWS):
        part = picked[i:i + ROWS]
        imgs = [sheet([x[6] for x in part[j:j + PER]], first=j + 1) for j in range(0, len(part), PER)]
        jobs.append((part, s2.ask(advise_question(cfg["teach"]["context"], goal, len(part), action_buttons), imgs, schema=ADVISE, key=f"advise{i // ROWS}", scale=1, timeout=900)))
    try:
        answers = [(part, (f.result() or {}).get("rows", [])) for part, f in jobs]
        meta_row = {"time": time.strftime("%F %T"), "asked": len(picked), "calls": len(jobs), "tokens": int(s2.tokens), "weekly_meter_percent": s2.meter()}
    finally:
        s2.close()
    stamp, saved = time.strftime("%m%d%H%M%S"), []
    for part, rows in answers:
        for e in rows:
            r_i = int(e["row"]) - 1
            if not (0 <= r_i < len(part)) or not e.get("useful"):
                continue
            bias = hint_bias(e["stick"], e["buttons"], e["hold_longer"], game.BUTTONS, action_buttons)
            if not np.any(bias != 0):
                continue
            pl, actor, tp, b, t, tk, fs = part[r_i]
            fname = f"hint-{stamp}-p{pl}-{actor.name}-b{b}-t{t}.npz"
            save(out / fname, tok=tk, bias=bias, thresh=np.float32(a.hint_thresh), goal=goal["star"], place=np.int16(pl),
                 stick=e["stick"], buttons=json.dumps(e["buttons"]), hold_longer=np.bool_(e["hold_longer"]), note=e["reason"])
            im = sheet([fs], first=pl)
            cv2.putText(im, f"p{pl} stick={e['stick']} btn={e['buttons']} hold={e['hold_longer']} | {e['reason'][:72]}",
                        (60, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(str(out / "preview" / f"{Path(fname).stem}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
            saved.append({"file": fname, "place": pl, "stick": e["stick"], "buttons": e["buttons"], "hold_longer": e["hold_longer"], "reason": e["reason"]})
    meta_row |= {"saved": len(saved), "hints": saved}
    with open(out / "advise.jsonl", "a") as fh:
        fh.write(json.dumps(meta_row) + "\n")
    print(json.dumps(meta_row, indent=1), flush=True)


PREF_SCHEMA = {"type": "object", "properties": {"pairs": {"type": "array", "items": {"type": "object", "properties": {
    "pair": {"type": "integer"}, "winner": {"type": "string", "enum": ["A", "B", "tie"]}, "strength": {"type": "integer", "enum": [1, 2]},
    "why": {"type": "string"}}, "required": ["pair", "winner", "strength", "why"], "additionalProperties": False}}},
    "required": ["pairs"], "additionalProperties": False}


def pref_question(context, goal, n):
    return (setting(context, goal) + coach(goal["know"]) +
            f" You are shown {n} PAIRS of short 6-second clips from this player's own gameplay, numbered 1 to {n}. "
            "Each pair has TWO consecutive rows: the odd row is Clip A and the even row right below it is Clip B (each row is 4 frames in time order, oldest on the left, 2 seconds apart). "
            "For EVERY pair, decide which clip shows better genuine progress, purposeful skill, or combat/objective execution toward the current goal — "
            "rewarding: moving decisively toward the objective or higher ground, recovering smoothly around obstacles/walls, dodging enemies/hazards, engaging/grabbing/damaging bosses, or collecting goal items; "
            "and PENALIZING: running into walls or shut bars, standing still, spamming pause/camera menus, wandering in circles, falling off ledges, or taking avoidable damage. "
            "Answer 'A' or 'B' with strength 2 (clear/decisive difference) or 1 (slight advantage), or 'tie' if both clips are equally stuck, paused, or indistinguishable. "
            "Answer with JSON {\"pairs\": [{\"pair\": 1, \"winner\": \"A\"|\"B\"|\"tie\", \"strength\": 1|2, \"why\": \"...\"}, ...]}.")


def _mine_pref_clips(run, reader, net, dev, span, a, rng):
    """Collect H1-clean candidate 8s temporal clips from a run's own tapes and frontier clips (ZERO telemetry, H1/H6).
    Priority signals are strictly pixel-sensed: high `top`/`rung` (re-read via kNN Reader), `pool/front` clips,
    `ev` (objective/progress/hurt), `cut` (death), and optional `wonders` world-model disagreement."""
    raw = []  # (prio, place_est, src_kind, clip_dict)
    arch_cache = {}

    def _shots(actor_dir):
        if actor_dir.name not in arch_cache:
            arch_cache[actor_dir.name] = archive(actor_dir)
        return arch_cache[actor_dir.name]

    # 1. Live actor tapes (default learning actors A* only so C* frozen controls remain strictly held-out!)
    actors_only = bool(getattr(a, "actors_only", 1))
    tapes_of = []
    for actor, tape_path in players(run):
        if actors_only and not actor.name.startswith("A"):
            continue
        tp, shots = Tape(tape_path), _shots(actor)
        if not shots:
            continue
        tapes_of.append((actor, tp, shots))
        stride = next(iter(shots.values()))[2]
        lo = max(tp.oldest + span + 2, min(shots) + span)
        hi = min(int(tp.t) - 1, max(t0 + v[3] * v[2] for t0, v in shots.items()) - 1)
        if hi <= lo:
            continue
        ticks = np.arange(-(-lo // stride) * stride, hi, stride * 2)
        if len(ticks) == 0:
            continue
        lit_all, cut_all, first_all, rung_all, ev_all = (np.asarray(getattr(tp, k)) for k in ("lit", "cut", "first", "rung", "ev"))
        lit = lit_all[ticks % tp.c]
        cut = cut_all[ticks % tp.c]
        rung = rung_all[ticks % tp.c]
        top_t = np.asarray(tp.top)[ticks % tp.c]
        # Scan per-clip window signals cleanly without reading tok yet
        for ti, t in enumerate(ticks):
            rows_w = np.arange(t - span, t + 1) % tp.c
            lit_w = lit_all[rows_w]
            fst_w = first_all[rows_w]
            ok_b = (lit_w.mean(0) > 0.85) & (~fst_w[1:].any(0))
            bs = np.flatnonzero(ok_b & lit[ti])
            if not len(bs):
                continue
            ev_w = ev_all[rows_w][:, bs]
            cut_w = cut_all[rows_w][:, bs]
            rung_w = rung_all[rows_w][:, bs]
            for bi, b in enumerate(bs):
                r_col = rung_w[:, bi]
                r_start = int(r_col[0])
                r_end = int(r_col[-1])
                r_max = int(max(int(rung[ti, b]), int(r_col.max())))
                r_drop = max(0, r_max - r_end)
                r_top = int(top_t[ti, b])
                has_obj = bool(ev_w[:, bi, 0].sum() > 0)
                has_prog = bool(ev_w[:, bi, 1].sum() > 0)
                has_hurt = bool(ev_w[:, bi, 2].sum() > 0)
                has_cut = bool(cut_w[:, bi].any() or cut[ti, b])
                prio = float(r_max) + 0.25 * float(r_top) + (30.0 if has_obj else 0.0) + (14.0 if has_hurt else 0.0) + (12.0 if has_cut else 0.0) + (6.0 if has_prog else 0.0) + (8.0 if r_drop >= 2 else 0.0)
                raw.append((prio, r_max, "tape", {"actor": actor, "tp": tp, "shots": shots, "b": int(b), "t": int(t), "hurt": has_hurt, "cut": has_cut, "obj": has_obj, "r_start": r_start, "r_end": r_end, "r_drop": r_drop, "r_top": r_top}))

    # Optional world-model epistemic disagreement (`wonders`) bonus on sampled tape windows
    if net is not None and tapes_of and getattr(a, "windows", 0) > 0:
        P, T = 448, 160
        wonder_map = {}
        n_win = min(int(a.windows), 128)
        for _ in range(0, n_win, 8):
            picks = []
            for _ in range(8):
                actor, tp, _ = tapes_of[int(rng.integers(len(tapes_of)))]
                b = int(rng.integers(tp.n))
                lo_w, hi_w = tp.oldest + P + 64, int(tp.ready()[b]) - T - 1
                if hi_w > lo_w:
                    picks.append((actor, tp, b, int(rng.integers(lo_w, hi_w))))
            if not picks:
                continue
            bt = {k: torch.as_tensor(v).to(dev) for k, v in stack_windows([read_window(tp, b, s0, T, P) for _, tp, b, s0 in picks]).items()}
            with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                h_w = unroll(net, bt)
                unsure, whole = wonders(net, h_w.float(), bt["pad"], P, T)
            unsure = torch.where(whole & bt["lit"][:, P:P + T], unsure, torch.zeros_like(unsure)).cpu().numpy()
            for (actor, _, b, s0), u in zip(picks, unsure, strict=True):
                k_max = int(np.argmax(u))
                wonder_map[(actor.name, b, (s0 + k_max) // STEP * STEP)] = float(u[k_max])
        if wonder_map:
            w_vals = np.array(list(wonder_map.values()), dtype=np.float32)
            w_scale = max(float(np.median(w_vals)), 1e-4)
            updated = []
            for prio, r_max, kind, meta in raw:
                if kind == "tape":
                    wv = wonder_map.get((meta["actor"].name, meta["b"], meta["t"] // STEP * STEP), 0.0)
                    if wv > 0:
                        prio += min(10.0, 4.0 * wv / w_scale)
                        meta["wonder"] = wv
                updated.append((prio, r_max, kind, meta))
            raw = updated

    # 2. H1-clean frontier clips saved by the learner (run/learn/learn.jsonl -> run/pool/front)
    if getattr(a, "include_front", 1) and (run / "learn" / "learn.jsonl").exists():
        front_dir = run / "pool" / "front"
        if front_dir.exists():
            seen_front = set()
            for line in open(run / "learn" / "learn.jsonl"):
                if "kept_front" not in line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if "kept_front" not in rec or "file" not in rec:
                    continue
                fpath = front_dir / rec["file"]
                if not fpath.exists() or fpath.name in seen_front:
                    continue
                seen_front.add(fpath.name)
                aname = str(rec["kept_front"]).split("-")[0]
                adir = run / aname
                if not adir.is_dir():
                    continue
                shots = _shots(adir)
                if not shots:
                    continue
                stride = next(iter(shots.values()))[2]
                at_tick = int(rec["at"])
                pl_rec = int(rec.get("place", 0))
                b = int(rec["body"])
                end_t = (at_tick // stride) * stride
                raw.append((float(pl_rec) + 8.0, pl_rec, "front", {"actor": adir, "shots": shots, "file": fpath, "at": at_tick, "t": end_t, "b": b, "place": pl_rec}))

    if len(raw) < 4:
        return []

    # Stratified candidate sub-pool (100% H1 pixel-sensed from own rung/top/front/events, ZERO telemetry, H6 universal):
    # Compute the fleet's own bottleneck ceiling `r_stall` directly from where lives top out (`r_top` 80th pct)
    # so we explicitly contrast breakthroughs (`front` / rung > r_stall) DIRECTLY against bottleneck stall/drop-off clips!
    min_pl = int(getattr(a, "frontier_min_place", 0))
    raw.sort(key=lambda x: x[0], reverse=True)
    top_vals = np.array([x[3].get("r_top", x[1]) for x in raw if x[2] == "tape" and x[3].get("r_top", x[1]) > 0], dtype=np.int64)
    r_stall = int(np.quantile(top_vals, 0.80)) if len(top_vals) else 1
    pl_vals = np.array([x[1] for x in raw if x[1] > 0], dtype=np.int64)
    high_thr = max(min_pl, r_stall + 1, int(np.quantile(pl_vals, 0.90)) if len(pl_vals) else 1)
    tier_front = [x for x in raw if x[2] == "front" or (x[1] >= high_thr and x[3].get("r_drop", 0) <= 1)]
    tier_stall = [x for x in raw if x[2] == "tape" and (
        (r_stall - 1 <= x[1] <= r_stall + 1 and x[3].get("r_end", x[1]) <= x[3].get("r_start", x[1]))
        or (x[1] >= r_stall - 1 and x[3].get("r_drop", 0) >= 2)
    )]
    tier_event = [x for x in raw if (x[3].get("hurt") or x[3].get("cut") or x[3].get("obj") or x[3].get("wonder", 0) > 0) and x not in tier_front]
    tier_gen = [raw[int(i)] for i in rng.integers(len(raw), size=min(len(raw), 320))]
    rng.shuffle(tier_front)
    tier_front.sort(key=lambda x: (x[1], x[0]), reverse=True)
    rng.shuffle(tier_stall)
    tier_stall.sort(key=lambda x: (x[3].get("r_drop", 0) >= 2, x[1]), reverse=True)
    rng.shuffle(tier_event)
    rng.shuffle(tier_gen)

    pool_cap = max(4 * a.n, 160) if getattr(a, "active", 1) else 2 * a.n
    quotas = [
        (tier_front, int(round(pool_cap * 0.45))),
        (tier_stall, int(round(pool_cap * 0.35))),
        (tier_event, int(round(pool_cap * 0.12))),
        (tier_gen, pool_cap),
    ]
    clips, embs = [], []
    seen_pos = set()

    def _collect(bucket, target_total):
        for prio, r_est, kind, meta in bucket:
            if len(clips) >= target_total or len(clips) >= pool_cap:
                break
            actor, b, t = meta["actor"], meta["b"], meta["t"]
            pos_key = (actor.name, b, t // (STEP * 4))
            if pos_key in seen_pos:
                continue
            if kind == "tape":
                tp = meta["tp"]
                rows = np.arange(t - span, t + 1) % tp.c
                if not bool(np.asarray(tp.lit[rows, b]).mean() > 0.85):
                    continue
                tk = tp.frames(rows, b)
                pad_c = np.asarray(tp.pad[rows, b])
                sc_c = np.asarray(tp.sc[rows, b])
                fst_c = np.asarray(tp.first[rows, b])
            else:
                try:
                    with np.load(meta["file"]) as z:
                        mlen = len(z["lit"])
                        idx_end = (mlen - 1) - (meta["at"] - t)
                        if idx_end < span or idx_end >= mlen:
                            continue
                        sl = slice(idx_end - span, idx_end + 1)
                        if not bool(np.asarray(z["lit"][sl]).mean() > 0.85):
                            continue
                        tk = np.asarray(z["tok"][sl])
                        pad_c = np.asarray(z["pad"][sl])
                        sc_c = np.asarray(z["sc"][sl])
                        fst_c = np.asarray(z["first"][sl])
                except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
                    continue

            emb = Reader.see(torch.as_tensor(tk[-1:]).to(dev))
            if len(reader) > 0 and float(reader.pause_prob_emb(emb)[0]) > 0.5:
                continue
            r_read = r_est
            if len(reader) > 0:
                soft_r, off_r, _, paused_r = reader.read(torch.as_tensor(tk[-1:]).to(dev), return_paused=True)
                if bool(paused_r[0]):
                    continue
                if float(off_r[0]) < 0.5:
                    r_read = max(r_read, int(round(float(soft_r[0]))))
            emb_cpu = emb[0].cpu()
            if embs and float((torch.stack(embs) @ emb_cpu).max()) > 0.94:
                continue
            fs = frames(meta["shots"], b, [t - STEP * j for j in range(FRAMES - 1, -1, -1)])
            if fs is None:
                continue
            seen_pos.add(pos_key)
            embs.append(emb_cpu)
            r_drop = int(meta.get("r_drop", 0))
            is_adv = bool(kind == "front" or (r_read > r_stall and r_drop <= 1))
            is_stall = bool(kind == "tape" and (
                (r_stall - 1 <= r_read <= r_stall + 1 and int(meta.get("r_end", r_read)) <= int(meta.get("r_start", r_read)))
                or (r_read >= r_stall - 1 and r_drop >= 2)
            ))
            clips.append({
                "prio": float(max(prio, r_read)),
                "place": int(r_read),
                "src": kind,
                "is_adv": is_adv,
                "is_stall": is_stall,
                "r_drop": r_drop,
                "actor": actor.name,
                "body": int(b),
                "t": int(t),
                "fs": fs,
                "tok": tk,
                "pad": pad_c,
                "sc": sc_c,
                "first": fst_c,
                "emb": emb_cpu,
            })

    target_cum = 0
    for bucket, quota in quotas:
        target_cum = min(pool_cap, target_cum + quota) if quota < pool_cap else pool_cap
        _collect(bucket, target_cum)
    # Top up from tier_front if earlier buckets had fewer than pool_cap
    if len(clips) < pool_cap:
        _collect(tier_front, pool_cap)
    return clips


def prefs(a):
    """Sample pairs of short temporal clips from a run's own tapes & frontier clips (zero telemetry, H1/H6),
    actively ranked by `PrefEnsemble` epistemic disagreement `std(p_k)` (H7: Astra calls fall as ensemble agrees).
    Supports `--dry 1` preview mode and safe `.lock`-protected atomic filing into `--prefs-dir`."""
    from couch.agent.s2 import S2
    run, store, out = Path(a.run), Path(a.store), Path(a.prefs_dir)
    dry = bool(getattr(a, "dry", 0))
    if not dry:
        out.mkdir(parents=True, exist_ok=True)
    goal = json.load(open(store / "goal.json"))
    cfg = load(a.game)
    dev = torch.device(a.device)
    reader = Reader(store, dev)
    reader.scan()
    span = STEP * FRAMES  # 80 ticks = 8.0s clip window for temporal h_t scoring
    rng = np.random.default_rng(a.seed)

    # Load trunk network if available (for wonders bonus + active PrefEnsemble scoring)
    net_path = Path(a.ckpt) if getattr(a, "ckpt", "") else (Path(a.net) if getattr(a, "net", "") else (run / "pool" / "policy.pt"))
    net = read_net(net_path, dev) if net_path.exists() else None

    clips = _mine_pref_clips(run, reader, net, dev, span, a, rng)
    if len(clips) < 2:
        raise SystemExit("no clean unpaused clip pairs assembled for prefs")

    active_info = {"mode": "heuristic_mix"}
    pairs = []
    use_active = bool(getattr(a, "active", 1)) and net is not None
    if use_active:
        ens = None
        pref_ckpt = getattr(a, "pref_ckpt", "")
        if pref_ckpt and Path(pref_ckpt).exists():
            ens, _ = load_pref_ensemble(pref_ckpt, device=dev)
            active_info["ens_source"] = str(pref_ckpt)
        elif getattr(net, "pref_ens", None) is not None:
            ens = net.pref_ens.to(dev).eval()
            active_info["ens_source"] = "net.pref_ens"
        else:
            pstore = PrefStore(out)
            pstore.scan(goal=goal["star"])
            if len(pstore) >= 12:
                clips_a = [{"tok": it["tok_a"], "pad": it["pad_a"], "sc": it["sc_a"], "first": it["first_a"]} for it in pstore.items]
                clips_b = [{"tok": it["tok_b"], "pad": it["pad_b"], "sc": it["sc_b"], "first": it["first_b"]} for it in pstore.items]
                ha, acta = encode_clips_with_net(net, clips_a, dev, reader=reader)
                hb, actb = encode_clips_with_net(net, clips_b, dev, reader=reader)
                ys = np.array([it["y"] for it in pstore.items], dtype=np.float32)
                keys = [it["name"] for it in pstore.items]
                ens, fit_st = fit_pref_ensemble(ha, acta, hb, actb, ys, keys=keys, d=net.d, device=dev, seed=a.seed)
                active_info["ens_source"] = f"fitted_on_{len(pstore)}_pairs"
                active_info["ens_train_acc"] = round(float(fit_st.get("pref_acc", 0.0)), 3)
            else:
                # Cold start: untrained randomized-prior ensemble still provides diversity/epistemic ranking
                ens = PrefEnsemble(d=net.d, seed=a.seed).to(dev).eval()
                active_info["ens_source"] = "cold_start_prior"

        h_cands, act_cands = encode_clips_with_net(net, clips, dev, reader=reader)
        with torch.no_grad():
            L = min(len(h) for h in h_cands)
            hs = torch.stack([h[-L:] for h in h_cands]).to(dev)
            ms = torch.stack([m[-L:] for m in act_cands]).to(dev)
            clip_scores = ens.score_clip_states(hs, ms)  # [M, K]
        clip_embs = torch.stack([c["emb"] for c in clips])
        clip_prios = np.array([c["prio"] for c in clips], dtype=np.float32)
        b_adv = np.array([c.get("is_adv", False) for c in clips], dtype=bool)
        b_stall = np.array([c.get("is_stall", False) for c in clips], dtype=bool)
        min_dis = float(getattr(a, "min_disagree", 0.03))
        sel = ActiveQuerySelector(ens, min_disagree=min_dis, max_uses_per_clip=1)
        ranked, sel_sum = sel.rank_pairs(
            clip_scores, clip_embs=clip_embs, clip_prios=clip_prios, n_select=a.n, rng=rng,
            frontier_frac=0.80, within_frontier_frac=0.50,
            boundary_adv=b_adv, boundary_stall=b_stall, boundary_frac=0.55,
        )
        active_info |= {"mode": "active_epistemic"} | sel_sum
        pairs = [(clips[i], clips[j], info) for i, j, info in ranked]
    else:
        for i in range(0, min(len(clips) - 1, 2 * a.n), 2):
            pairs.append((clips[i], clips[i + 1], {"std_p": 0.0, "mean_p": 0.5, "bald_mi": 0.0, "prio": max(clips[i]["prio"], clips[i + 1]["prio"])}))

    per_call = 6  # 6 pairs = 12 rows per call
    max_calls = int(getattr(a, "max_calls", 12))
    if max_calls > 0:
        pairs = pairs[: max_calls * per_call]

    pl_hist = {}
    src_hist = {}
    both_high = 0
    for ca, cb, _ in pairs:
        for c in (ca, cb):
            pl_hist[str(c["place"])] = pl_hist.get(str(c["place"]), 0) + 1
            src_hist[c["src"]] = src_hist.get(c["src"], 0) + 1
        if ca["place"] >= 24 and cb["place"] >= 24:
            both_high += 1

    preview_meta = {
        "clips_mined": len(clips),
        "pairs_selected": len(pairs),
        "estimated_calls": -(-len(pairs) // per_call) if pairs else 0,
        "both_frontier_ge24_pairs": both_high,
        "place_hist": dict(sorted(pl_hist.items(), key=lambda kv: int(kv[0]))),
        "source_hist": src_hist,
        "active": active_info,
    }
    if not pairs:
        print(json.dumps(preview_meta | {"note": "ensemble already agrees below min_disagree; 0 Astra calls needed (H7)"}, indent=1), flush=True)
        return

    if dry:
        pdir = Path(getattr(a, "preview_dir", "") or "/tmp/swarm_pref_coach/dry_preview")
        pdir.mkdir(parents=True, exist_ok=True)
        for idx_p, (ca, cb, info) in enumerate(pairs[:12]):
            im = sheet([ca["fs"], cb["fs"]], first=2 * idx_p + 1)
            cv2.putText(im, f"P{idx_p + 1} std={info['std_p']:.3f} pA={info['mean_p']:.2f} pl=({ca['place']},{cb['place']}) src=({ca['src']},{cb['src']})",
                        (60, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(str(pdir / f"pair_{idx_p + 1:02d}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(json.dumps(preview_meta | {"dry": True, "preview_dir": str(pdir)}, indent=1), flush=True)
        return

    s2 = S2(model=a.model, effort=a.effort, base=BASE, instructions=DEV, log=str(out / "s2.jsonl"), timeout=900, workers=4, max_weekly=a.max_weekly)
    jobs = []
    for i in range(0, len(pairs), per_call):
        part = pairs[i:i + per_call]
        rows_fs = [c["fs"] for ca, cb, _ in part for c in (ca, cb)]
        imgs = [sheet(rows_fs[j:j + 2], first=j + 1) for j in range(0, len(rows_fs), 2)]
        jobs.append((part, s2.ask(pref_question(cfg["teach"]["context"], goal, len(part)), imgs, schema=PREF_SCHEMA, key=f"prefs{i // per_call}", scale=1, timeout=900)))
    try:
        answers = [(part, (f.result() or {}).get("pairs", [])) for part, f in jobs]
        meta = {"time": time.strftime("%F %T"), "pairs_asked": len(pairs), "calls": len(jobs), "tokens": int(s2.tokens), "weekly_meter_percent": s2.meter()} | preview_meta
    finally:
        s2.close()
    stamp, saved, ties = time.strftime("%m%d%H%M%S"), 0, 0
    with locked(out):
        for ci, (part, ans_rows) in enumerate(answers):
            for e in ans_rows:
                pi = int(e["pair"]) - 1
                if not (0 <= pi < len(part)):
                    continue
                if e["winner"] == "tie":
                    ties += 1
                    continue
                ca, cb, info = part[pi]
                y = float(e["strength"]) * (1.0 if e["winner"] == "A" else -1.0)
                fname = f"pref-{stamp}-{ci:02d}-{pi:02d}-{ca['actor']}_b{ca['body']}_vs_{cb['actor']}_b{cb['body']}.npz"
                save(out / fname, tok_a=ca["tok"], pad_a=ca["pad"], sc_a=ca["sc"], first_a=ca["first"],
                     tok_b=cb["tok"], pad_b=cb["pad"], sc_b=cb["sc"], first_b=cb["first"],
                     y=np.float32(y), goal=goal["star"], why=e["why"], source=str(active_info["mode"]),
                     std_p=np.float32(info["std_p"]), place_a=np.int16(ca["place"]), place_b=np.int16(cb["place"]))
                saved += 1
        meta["saved"] = saved
        meta["ties"] = ties
        with open(out / "prefs.jsonl", "a") as fh:
            fh.write(json.dumps(meta) + "\n")
    print(json.dumps(meta, indent=1), flush=True)


def _stick_name(cell: int, still_cell: int = STILL) -> str:
    if int(cell) == int(still_cell):
        return "still"
    dx, dy, mag = stick_dir(int(cell))
    ang = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0
    names = ("right", "up_right", "up", "up_left", "left", "down_left", "down", "down_right")
    name = names[int((ang + 22.5) // 45) % 8]
    return f"half_{name}" if mag < 2 else name


def _describe_pad(pad_seq: np.ndarray, buttons: tuple[str, ...], still_cell: int = STILL) -> str:
    """Summarize the executed controller pad at the decision frame and across the prior ~2s."""
    last = pad_seq[-1]
    s_last = _stick_name(int(last[0]), still_cell)
    b_last = [buttons[i] for i in range(min(len(buttons), len(last) - 1)) if int(last[1 + i]) > 0]
    win = pad_seq[-min(20, len(pad_seq)):]
    s_counts = {}
    for c in win[:, 0]:
        nm = _stick_name(int(c), still_cell)
        s_counts[nm] = s_counts.get(nm, 0) + 1
    top_s = sorted(s_counts.items(), key=lambda kv: kv[1], reverse=True)[:2]
    s_hist = ", ".join(f"{k}({int(round(100 * v / len(win)))}%)" for k, v in top_s)
    b_hist = []
    for i in range(min(len(buttons), win.shape[1] - 1)):
        frac = float((win[:, 1 + i] > 0).mean())
        if frac >= 0.05:
            b_hist.append(f"{buttons[i]}({int(round(100 * frac))}%)")
    return f"at DECISION: stick={s_last}, buttons={'+'.join(b_last) or 'none'} | prior 2s: stick={s_hist}, buttons={','.join(b_hist) or 'none'}"


def critique_sheet(clips_part, step_f: int, first: int = 1):
    """Render 4-frame causal strips: [-2*dt, -dt, DECISION (green frame), +dt OUTCOME]."""
    dt = step_f / 10.0
    rows = []
    for idx, c in enumerate(clips_part):
        tiles = []
        tags = [f"-{2 * dt:.1f}s", f"-{dt:.1f}s", f"DECISION (0.0s) [{c['pad_short']}]", f"+{dt:.1f}s OUTCOME {c['out_tag']}".strip()]
        for fi, (f, label) in enumerate(zip(c["fs"], tags, strict=True)):
            img = full(f).copy()
            cap = np.zeros((22, 320, 3), np.uint8)
            if fi == 2:
                cv2.rectangle(img, (1, 1), (318, 238), (40, 230, 80), 3)
                cap[:] = (15, 70, 20)
                col = (220, 255, 220)
            elif fi == 3 and c["out_tag"]:
                cv2.rectangle(img, (1, 1), (318, 238), (235, 70, 50), 2)
                cap[:] = (80, 20, 15)
                col = (255, 220, 200)
            else:
                col = (235, 235, 235)
            cv2.putText(cap, label[:44], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            tiles += [np.concatenate([img, cap], 0), np.full((262, 6, 3), 255, np.uint8)]
        tag = np.zeros((262, 56, 3), np.uint8)
        text = str(first + idx)
        cv2.putText(tag, text, (4, 136), cv2.FONT_HERSHEY_SIMPLEX, 1.4 if len(text) < 2 else 0.9, (255, 255, 255), 3 if len(text) < 2 else 2, cv2.LINE_AA)
        rows.append(np.concatenate([tag] + tiles[:-1], 1))
    gap = np.full((10, rows[0].shape[1], 3), 255, np.uint8)
    return np.concatenate(sum([[r, gap] for r in rows], [])[:-1], 0)


def critique_schema(action_buttons):
    btn_enum = ["keep", "none"] + [str(b).strip().upper() for b in action_buttons]
    return {
        "type": "object",
        "properties": {
            "clips": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "clip": {"type": "integer"},
                        "mistake": {"type": "boolean"},
                        "confidence": {"type": "string", "enum": ["high", "low"]},
                        "stick": {"type": "string", "enum": ["keep", "still", "up", "up_right", "right", "down_right", "down", "down_left", "left", "up_left"]},
                        "button": {"type": "string", "enum": btn_enum},
                        "why": {"type": "string"},
                    },
                    "required": ["clip", "mistake", "confidence", "stick", "button", "why"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["clips"],
        "additionalProperties": False,
    }


def critique_question(cfg, goal, clips_part, step_f: int, action_buttons):
    dt = step_f / 10.0
    btns = ", ".join(action_buttons)
    header = cfg.get("brief", "").strip() + "\n"
    if goal is not None:
        header += setting(cfg["teach"]["context"], goal) + coach(goal["know"]) + "\n"
    else:
        header += cfg.get("teach", {}).get("context", "") + "\n"
    pad_lines = "\n".join(f"Clip {i + 1} (frame spacing {c['step_f'] / 10.0:.1f}s): {c['pad_desc']}." for i, c in enumerate(clips_part))
    return (
        header
        + f"You are coaching a learning player by reviewing {len(clips_part)} short gameplay clips numbered 1 to {len(clips_part)} at the left. "
        + "Each row has 4 frames in time order (exact spacing labeled under each frame and listed below): Frame 1 (-2*dt), Frame 2 (-dt), "
        + "Frame 3 (GREEN BORDER = the DECISION moment), and Frame 4 (the OUTCOME +dt later).\n"
        + f"Recorded controller input for each clip:\n{pad_lines}\n"
        + "For EVERY clip, examine Frame 3 (the DECISION moment) and compare it with Frame 4 (the OUTCOME) and the recorded controller input. "
        + "Decide whether the player made a clear mistake, missed a critical opportunity (such as grabbing/attacking/interacting with an enemy or boss, jumping an obstacle, turning around a wall, or avoiding a fall/hit), "
        + "or pressed an unhelpful button at Frame 3:\n"
        + "- mistake: true if a clear corrective controller action AT FRAME 3 would directly improve survival, traversal, or beating the objective.\n"
        + "- confidence: 'high' ONLY if Frame 3 is a clear, unpaused gameplay frame where the exact camera-relative stick direction and/or action button is unambiguous; "
        + "otherwise 'low' (low-confidence answers are discarded so never guess).\n"
        + "- stick: the camera-relative stick direction AT FRAME 3 among [keep, still, up, up_right, right, down_right, down, down_left, left, up_left]. "
        + "Use 'keep' if stick movement was already fine (e.g. only a button press was missing). Remember stick 'up' moves away from the camera, 'down' toward the camera, 'left'/'right' across the screen.\n"
        + f"- button: choose ONE among [keep, none, {btns}]. Use 'keep' if button usage was fine, 'none' if the player pressed an unhelpful button (e.g. jumping off a narrow ledge), "
        + f"or the exact single action button ({btns}) to press AT FRAME 3. NEVER suggest pause or camera buttons.\n"
        + "- why: one crisp concrete sentence explaining what went wrong or was missed and why the prescribed action at Frame 3 fixes it.\n"
        + "Answer with JSON {\"clips\": [{\"clip\": 1, \"mistake\": ..., \"confidence\": ..., \"stick\": ..., \"button\": ..., \"why\": ...}, ...]}."
    )


def _mine_critique_clips(run_dirs, reader, dev, step_req: int, a, rng, existing_embs):
    """H1-pure pixel-only mining of high-leverage decision moments across one or more runs (ZERO telemetry)."""
    clip_len = 65  # 6.5s history ending at Decision Frame 3 (L >= EFF + 4 for Net unroll)
    raw = []  # (prio, place_est, bucket_kind, meta)
    for run in run_dirs:
        for actor, tape_path in players(run):
            tp, shots = Tape(tape_path), archive(actor)
            if not shots:
                continue
            arch_stride = next(iter(shots.values()))[2]
            step_f = arch_stride if step_req <= arch_stride else ((step_req + arch_stride - 1) // arch_stride) * arch_stride
            lo = max(tp.oldest + clip_len + 2, min(shots) + 2 * step_f)
            hi = min(int(tp.t) - 2 * step_f - 1, max(t0 + v[3] * v[2] for t0, v in shots.items()) - step_f - 1)
            if hi <= lo:
                continue
            ticks = np.arange(-(-lo // arch_stride) * arch_stride, hi, arch_stride)
            if len(ticks) == 0:
                continue
            lit_all, cut_all, first_all, rung_all, ev_all, went_all = (
                np.asarray(getattr(tp, k)) for k in ("lit", "cut", "first", "rung", "ev", "went")
            )
            lit = lit_all[ticks % tp.c]
            rung = rung_all[ticks % tp.c]
            top_t = np.asarray(tp.top)[ticks % tp.c]
            for ti, t in enumerate(ticks):
                t_i = int(t)
                hist_rows = np.arange(t_i - clip_len + 1, t_i + 1) % tp.c
                fut_rows = np.arange(t_i + 1, t_i + step_f + 1) % tp.c
                fut2_rows = np.arange(t_i + step_f + 1, t_i + 2 * step_f + 1) % tp.c
                recent_rows = hist_rows[-max(10, step_f // 2):]
                # Decision Frame 3 must be clean live play BEFORE any death wipe, hurt knockback, or mid-fall drop!
                ok_b = (
                    lit[ti]
                    & (lit_all[hist_rows].mean(0) > 0.85)
                    & (~first_all[hist_rows[1:]].any(0))
                    & (~cut_all[hist_rows].any(0))
                    & (~cut_all[fut_rows].any(0))  # avoids Frame 3 landing inside the death wipe!
                    & (ev_all[recent_rows, :, 2].sum(0) == 0)
                    & (went_all[recent_rows].sum(0) >= -0.005)
                )
                bs = np.flatnonzero(ok_b)
                if not len(bs):
                    continue
                ev_fut = ev_all[fut_rows][:, bs]
                cut_fut2 = cut_all[fut2_rows][:, bs]
                went_fut = went_all[fut_rows][:, bs]
                rung_h = rung_all[hist_rows[-step_f:]][:, bs]
                for bi, b in enumerate(bs):
                    r_at = int(max(int(rung[ti, b]), int(rung_h[:, bi].max())))
                    r_top = int(top_t[ti, b])
                    fut_hurt = bool(ev_fut[:, bi, 2].sum() > 0)
                    fut_cut = bool(cut_fut2[:, bi].any())
                    fut_drop = bool(went_fut[:, bi].sum() < -0.005)
                    fut_obj = bool(ev_fut[:, bi, 0].sum() > 0)
                    if fut_obj:
                        continue  # Already succeeded at objective; no mistake critique needed
                    has_bad = fut_hurt or fut_cut or fut_drop
                    out_tags = []
                    if fut_cut:
                        out_tags.append("DIED")
                    if fut_hurt:
                        out_tags.append("HURT")
                    if fut_drop:
                        out_tags.append("DROP")
                    prio = (
                        float(r_at) * 1.5
                        + 0.25 * float(r_top)
                        + (18.0 if fut_cut else 0.0)
                        + (14.0 if fut_hurt else 0.0)
                        + (12.0 if fut_drop else 0.0)
                    )
                    raw.append((
                        prio, r_at, has_bad,
                        {
                            "run": run.name, "actor": actor, "tp": tp, "shots": shots, "b": int(b), "t": t_i,
                            "step_f": int(step_f), "r_top": r_top, "out_tag": f"[{'/'.join(out_tags)}]" if out_tags else "",
                            "fut_hurt": fut_hurt, "fut_cut": fut_cut, "fut_drop": fut_drop,
                        },
                    ))
    if not raw:
        return []
    min_pl = int(getattr(a, "frontier_min_place", 0))
    max_pl = int(getattr(a, "max_place", 0))
    if max_pl > 0:
        raw = [x for x in raw if x[1] <= max_pl]
    if not raw:
        return []
    pl_vals = np.array([x[1] for x in raw if x[1] > 0], dtype=np.int64)
    high_thr = max(min_pl, int(np.quantile(pl_vals, 0.90)) if len(pl_vals) else 0)
    top_pl = int(np.quantile(pl_vals, 0.99)) if len(pl_vals) else 0

    # Universal H6 empirical choke-point (mode stall place): the upper-half place where the most lives top out
    # (e.g. a narrow bridge/turn where 95% of climbs drop before the summit).
    stall_peaks = np.array([x[1] for x in raw if x[1] >= max(min_pl, high_thr - 1) and x[1] == x[3]["r_top"]], dtype=np.int64)
    mode_pl = int(np.bincount(stall_peaks).argmax()) if len(stall_peaks) else high_thr

    b_front_bad = [x for x in raw if x[1] >= high_thr and x[2]]
    b_stall_mode = [x for x in raw if mode_pl <= x[1] <= mode_pl + 1 and x[1] == x[3]["r_top"]]
    b_front_top = [x for x in raw if x[1] >= max(high_thr, top_pl - 2) and not x[2]]
    b_any_bad = [x for x in raw if x[1] < high_thr and x[2]]
    b_front_bad.sort(key=lambda x: (x[1], x[0]), reverse=True)
    b_stall_mode.sort(key=lambda x: (x[2], x[0]), reverse=True)
    b_front_top.sort(key=lambda x: (x[1], x[0]), reverse=True)
    rng.shuffle(b_any_bad)
    b_any_bad.sort(key=lambda x: x[0], reverse=True)

    # Light jitter inside identical-place bands so we sample diverse bodies/moments rather than one episode
    def _jitter_sort(bucket):
        if not bucket:
            return []
        scored = [(x[0] + float(rng.uniform(0.0, 2.5)), x) for x in bucket]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [pair[1] for pair in scored]

    b_front_bad = _jitter_sort(b_front_bad)
    rng.shuffle(b_stall_mode)
    b_front_top = _jitter_sort(b_front_top)
    b_any_bad = _jitter_sort(b_any_bad)

    target_n = int(a.n)
    quotas = [
        (b_stall_mode, int(round(target_n * 0.35))),
        (b_front_bad, int(round(target_n * 0.35))),
        (b_front_top, int(round(target_n * 0.20))),
        (b_any_bad, target_n),
    ]
    game = adapter.game(a.game)
    still_cell = int(getattr(game, "STILL", STILL))
    clips = []
    embs = list(existing_embs)
    seen_pos = set()

    def _collect(bucket, cap_total, require_off_way=False):
        for prio, r_est, has_bad_i, meta in bucket:
            if len(clips) >= cap_total or len(clips) >= target_n:
                break
            actor, tp, b, t, step_f = meta["actor"], meta["tp"], meta["b"], meta["t"], meta["step_f"]
            pos_key = (meta["run"], actor.name, b, t // (step_f * 2))
            if pos_key in seen_pos:
                continue
            rows = np.arange(t - clip_len + 1, t + 1) % tp.c
            tk = tp.frames(rows, b)
            emb = Reader.see(torch.as_tensor(tk[-1:]).to(dev))
            r_read = r_est
            out_tag = meta["out_tag"]
            off_way_hit = False
            if reader is not None and len(reader) > 0:
                if float(reader.pause_prob_emb(emb)[0]) > 0.5:
                    continue
                soft_r, off_r, _, paused_r = reader.read(torch.as_tensor(tk[-1:]).to(dev), return_paused=True)
                if bool(paused_r[0]):
                    continue
                if float(off_r[0]) < 0.5:
                    r_read = max(r_read, int(round(float(soft_r[0]))))
                # Universal H1 cliff/pit fall detector: on-path at Decision Frame 3 (off<0.35) -> off-path (+2*dt, off>=0.70)!
                if float(off_r[0]) < 0.35 and (t + 2 * step_f) < int(tp.t):
                    tk_fut = tp.frames([(t + 2 * step_f) % tp.c], b)
                    _, off_f, _, psd_f = reader.read(torch.as_tensor(tk_fut).to(dev), return_paused=True)
                    if (not bool(psd_f[0])) and float(off_f[0]) >= 0.70:
                        off_way_hit = True
                        if not out_tag:
                            out_tag = "[OFF_WAY]"
            if require_off_way and not (has_bad_i or off_way_hit):
                continue
            if min_pl > 0 and r_read < min_pl:
                continue
            if max_pl > 0 and r_read > max_pl:
                continue
            emb_cpu = emb[0].cpu()
            if embs and float((torch.stack(embs) @ emb_cpu).max()) > 0.88:
                continue
            fs = frames(meta["shots"], b, [t - 2 * step_f, t - step_f, t, t + step_f])
            if fs is None or fs[2].shape[1] < 160:
                continue
            pad_c = np.asarray(tp.pad[rows, b])
            sc_c = np.asarray(tp.sc[rows, b])
            fst_c = np.asarray(tp.first[rows, b])
            last_p = pad_c[-1]
            b_now = [game.BUTTONS[i] for i in range(min(len(game.BUTTONS), len(last_p) - 1)) if int(last_p[1 + i]) > 0]
            pad_short = f"{_stick_name(int(last_p[0]), still_cell)}/{'+'.join(b_now) or '-'}"
            seen_pos.add(pos_key)
            embs.append(emb_cpu)
            clips.append({
                "prio": float(prio),
                "place": int(r_read),
                "run": meta["run"],
                "actor": actor.name,
                "body": int(b),
                "t": int(t),
                "step_f": int(step_f),
                "out_tag": out_tag,
                "fs": fs,
                "tok": tk,
                "pad": pad_c,
                "sc": sc_c,
                "first": fst_c,
                "pad_short": pad_short,
                "pad_desc": _describe_pad(pad_c, game.BUTTONS, still_cell),
            })

    cum = 0
    for bi_q, (bucket, q_n) in enumerate(quotas):
        cum = min(target_n, cum + q_n) if q_n < target_n else target_n
        _collect(bucket, cum, require_off_way=(bi_q == 0 and reader is not None and len(reader) > 0))
    if len(clips) < target_n:
        _collect(b_front_bad + b_front_top + b_any_bad + b_stall_mode, target_n)
    return clips


def critique(a):
    """Show causal 4-frame failure/frontier clips from the agent's own play (ZERO telemetry, H1/H6/H7)
    to the teacher and file high-confidence corrective `(stick, button)` critiques for learner distillation."""
    from couch.agent.s2 import S2
    run_list = list(getattr(a, "runs", []) or [])
    if getattr(a, "run", ""):
        run_list = [p.strip() for p in str(a.run).split(",") if p.strip()] + run_list
    run_dirs = [Path(p) for p in run_list if Path(p).is_dir()]
    if not run_dirs:
        raise SystemExit("critique requires --run <dir> or --runs <dir1> <dir2> ...")
    store, out = Path(a.store), Path(a.critiques_dir)
    dry = bool(getattr(a, "dry", 0))
    if not dry:
        out.mkdir(parents=True, exist_ok=True)
        (out / "preview").mkdir(exist_ok=True)
    goal_path = store / "goal.json"
    goal = json.load(open(goal_path)) if goal_path.exists() else None
    goal_name = goal["star"] if goal is not None else a.game
    cfg = load(a.game)
    game = adapter.game(a.game)
    action_buttons = [str(b).strip().upper() for b in cfg.get("action_buttons", list(game.BUTTONS))]
    dev = torch.device(a.device)
    reader = Reader(store, dev) if store.exists() else None
    if reader is not None:
        reader.scan()

    # Visual deduplication against already-filed critiques for this goal
    existing_embs = []
    if out.exists():
        for f in sorted(out.glob("*.npz")):
            try:
                with np.load(f) as z:
                    if "goal" in z.files and str(z["goal"]) != goal_name:
                        continue
                    tk_e = np.asarray(z["tok"])[-1:]
                    existing_embs.append(Reader.see(torch.as_tensor(tk_e).to(dev))[0].cpu())
            except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
                continue

    rng = np.random.default_rng(a.seed)
    clips = _mine_critique_clips(run_dirs, reader, dev, int(getattr(a, "stride", 10)), a, rng, existing_embs)
    if not clips:
        raise SystemExit("no clean unpaused critique clips mined")

    per_call = 6
    max_calls = int(getattr(a, "max_calls", 6))
    if max_calls > 0:
        clips = clips[: max_calls * per_call]

    pl_hist = {}
    tag_hist = {}
    for c in clips:
        pl_hist[str(c["place"])] = pl_hist.get(str(c["place"]), 0) + 1
        k_t = c["out_tag"] or "FRONTIER"
        tag_hist[k_t] = tag_hist.get(k_t, 0) + 1
    summary = {
        "clips_selected": len(clips),
        "estimated_calls": -(-len(clips) // per_call),
        "place_hist": dict(sorted(pl_hist.items(), key=lambda kv: int(kv[0]))),
        "tag_hist": tag_hist,
        "existing_critiques": len(existing_embs),
        "action_buttons": action_buttons,
    }
    if dry:
        pdir = Path(getattr(a, "preview_dir", "") or "/tmp/critique_dry_preview")
        pdir.mkdir(parents=True, exist_ok=True)
        for j in range(0, len(clips), PER):
            part = clips[j:j + PER]
            im = critique_sheet(part, part[0]["step_f"], first=j + 1)
            cv2.imwrite(str(pdir / f"sheet_{j // PER + 1:02d}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(json.dumps(summary | {"dry": True, "preview_dir": str(pdir)}, indent=1), flush=True)
        return

    schema = critique_schema(action_buttons)
    s2 = S2(model=a.model, effort=a.effort, base=BASE, instructions=DEV, log=str(out / "s2.jsonl"), timeout=900, workers=4, max_weekly=a.max_weekly)
    jobs = []
    for i in range(0, len(clips), per_call):
        part = clips[i:i + per_call]
        imgs = [critique_sheet(part[j:j + PER], part[j]["step_f"], first=j + 1) for j in range(0, len(part), PER)]
        jobs.append((part, s2.ask(critique_question(cfg, goal, part, part[0]["step_f"], action_buttons), imgs, schema=schema, key=f"critique{i // per_call}", scale=1, timeout=900)))
    try:
        answers = [(part, (f.result() or {}).get("clips", [])) for part, f in jobs]
        meta = {"time": time.strftime("%F %T"), "asked": len(clips), "calls": len(jobs), "tokens": int(s2.tokens), "weekly_meter_percent": s2.meter()} | summary
    finally:
        s2.close()

    all_btns = [str(b).strip().upper() for b in game.BUTTONS]
    allowed_set = set(action_buttons)
    stamp, saved, dropped = time.strftime("%m%d%H%M%S"), [], 0
    with locked(out):
        for ci, (part, rows) in enumerate(answers):
            for e in rows:
                idx = int(e["clip"]) - 1
                if not (0 <= idx < len(part)):
                    continue
                if not e.get("mistake") or str(e.get("confidence", "")).lower() != "high":
                    dropped += 1
                    continue
                stick_str = str(e.get("stick", "keep")).strip().lower()
                btn_str = str(e.get("button", "keep")).strip().upper()
                if stick_str == "still":
                    s_mode, s_xy = 1, np.zeros(2, dtype=np.float32)
                elif stick_str in _DIRS:
                    s_mode, s_xy = 2, np.asarray(_DIRS[stick_str], dtype=np.float32)
                else:
                    s_mode, s_xy = 0, np.zeros(2, dtype=np.float32)
                if btn_str == "NONE":
                    b_mode, b_idx = 2, -1
                elif btn_str in allowed_set and btn_str in all_btns:
                    b_mode, b_idx = 1, all_btns.index(btn_str)
                else:
                    b_mode, b_idx = 0, -1
                if s_mode == 0 and b_mode == 0:
                    dropped += 1
                    continue
                c = part[idx]
                fname = f"crit-{stamp}-{ci:02d}-{idx:02d}-p{c['place']}-{c['run']}-{c['actor']}_b{c['body']}_t{c['t']}.npz"
                save(
                    out / fname,
                    tok=c["tok"], pad=c["pad"], sc=c["sc"], first=c["first"],
                    stick_mode=np.int8(s_mode), stick_xy=s_xy, btn_mode=np.int8(b_mode), btn_idx=np.int16(b_idx),
                    goal=goal_name, stick=stick_str, button=btn_str.lower(), why=str(e.get("why", "")),
                    place=np.int16(c["place"]), actor=f"{c['run']}/{c['actor']}", body=np.int16(c["body"]), tick=np.int64(c["t"]),
                )
                im = critique_sheet([c], c["step_f"], first=c["place"])
                banner = np.zeros((28, im.shape[1], 3), np.uint8)
                txt = f"p{c['place']} {c['run']}/{c['actor']} b{c['body']} t{c['t']} | ACT: stick={stick_str} btn={btn_str.lower()} | {str(e.get('why', ''))[:110]}"
                cv2.putText(banner, txt, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 255, 255), 1, cv2.LINE_AA)
                prev_im = np.concatenate([banner, im], 0)
                cv2.imwrite(str(out / "preview" / f"{Path(fname).stem}.jpg"), prev_im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
                saved.append({"file": fname, "place": c["place"], "run": c["run"], "actor": c["actor"], "body": c["body"], "t": c["t"],
                              "pad": c["pad_short"], "stick": stick_str, "button": btn_str.lower(), "why": e.get("why", "")})
        meta |= {"saved": len(saved), "dropped": dropped, "critiques": saved}
        with open(out / "critiques.jsonl", "a") as fh:
            fh.write(json.dumps(meta) + "\n")
    print(json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="The teacher places frames of the agent's own play on its ladder of places to the goal (the places from where a life begins to the star, in order, written "
                                             "once by the teacher from what it knows of the game). snap picks moments from a run's tapes without telemetry (evenly, where the network's own place reading is least sure, and "
                                             "where it reads furthest) and keeps each one's frame tokens and its last 6 s at 320 px; ask shows them to the teacher twelve to a call and files each frame it placed in the "
                                             "store, which every run's learner fits the place reading on; films has it watch the lives that climbed furthest, of every actor that keeps a tape")
    ap.add_argument("what", choices=("snap", "ask", "fit", "confirm", "loop", "stages", "shift", "progress", "check", "films", "debrief", "land", "advise", "prefs", "critique"))
    ap.add_argument("--hints-dir", default=str(REPO / "runs/core/one/hints"), help="advise: folder where exploration hint .npz files are written")
    ap.add_argument("--prefs-dir", default=str(REPO / "runs/core/one/prefs"), help="prefs: folder where pairwise temporal preference clips .npz are written")
    ap.add_argument("--critiques-dir", default=str(REPO / "runs/core/one/critiques"), help="critique: folder where learner-only action critique clips .npz are written")
    ap.add_argument("--runs", nargs="*", default=[], help="critique: one or more run directories to mine causal decision clips from")
    ap.add_argument("--stride", type=int, default=10, help="critique: desired tick spacing between frames (automatically aligned to archive stride)")
    ap.add_argument("--max-place", type=int, default=0, help="critique: optional maximum pixel-sensed place to focus choke-point mining (0=unlimited)")
    ap.add_argument("--pref-ckpt", default="", help="prefs: optional saved PrefEnsemble checkpoint for active epistemic-disagreement selection")
    ap.add_argument("--active", type=int, default=1, help="prefs: 1 uses PrefEnsemble epistemic disagreement std(p_k) to actively rank clip pairs (H7)")
    ap.add_argument("--min-disagree", type=float, default=0.03, help="prefs: minimum ensemble epistemic disagreement std(p_k) required to query teacher (H7)")
    ap.add_argument("--include-front", type=int, default=1, help="prefs: 1 also mines H1-clean learner frontier clips from run/learn/learn.jsonl -> pool/front")
    ap.add_argument("--frontier-min-place", type=int, default=0, help="prefs: optional minimum pixel-sensed place to prioritize in frontier clip mining")
    ap.add_argument("--max-calls", type=int, default=12, help="prefs: hard safety cap on teacher API calls per invocation (6 pairs/call)")
    ap.add_argument("--preview-dir", default="", help="prefs: directory where --dry 1 preview contact sheets are saved")
    ap.add_argument("--target-places", default="", help="advise: comma-separated ladder place numbers to sample moments from (empty: auto-select top frontier)")
    ap.add_argument("--hint-thresh", type=float, default=0.78, help="advise: cosine similarity threshold for hint activation")
    ap.add_argument("--refine", type=int, default=0, help="loop: accepted and ignored (the ladder is rewritten between legs, coach.py debrief, never under a running learner)")
    ap.add_argument("--front-for", type=int, default=60, help="snap: the front is a body's moments 2 to this many seconds after a paid step at the edge")
    ap.add_argument("--run", default="")
    ap.add_argument("--net", default="", help="snap: the network whose place reading picks moments (default: the run's published one)")
    ap.add_argument("--ckpt", default="", help="fit: the network whose place reading is fitted on the store")
    ap.add_argument("--out", default="", help="fit: where the fitted network is written")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--store", default=str(REPO / "runs/core/one/places"))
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
    ap.add_argument("--review", default="high", help="debrief: effort of the call in which the teacher reviews the films together, writes its notes and rewrites the ladder where it stalls")
    ap.add_argument("--legs", nargs="*", default=[], help="debrief: the finished runs whose own-sense results the teacher is shown (default: the last six leg* folders beside --run)")
    ap.add_argument("--lives", type=int, default=12, help="films: the lives watched, those that held the furthest place longest")
    ap.add_argument("--dry", type=int, default=0, help="films: 1 writes the films to the store's films/ and asks nothing")
    ap.add_argument("--past", type=int, default=0, help="films: N first asks where every life ends that read within one place of the fleet's top (its last row, 36 films a call, at most 16 x --lives lives; a life asked about before, films/ends.json, is not asked again), and has only the lives that end at a place with fewer than N placed files (at least the 3 a place needs to be read) placed in full, each watched on, up to three more films, for as long as the teacher places its end at such a place. 11-25: ranked by places climbed, the control's second warp was 112th of 334 lives, because the reader read the ledge under the King as places 11-17")
    ap.add_argument("--frontier", type=int, default=0, help="snap: 1 keeps only the top of the fleet's play (top, beyond, front, far), as the loop does while the teacher's meter is at its cap")
    ap.add_argument("--kinds", default="", help="ask: only pending moments of these kinds (a comma list of top, beyond, far, front, even, wonder, unsure, screen)")
    ap.add_argument("--least", type=float, default=0.0, help="ask: only pending moments the place reader read at least this far along when they were picked")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"snap": snap, "ask": ask, "fit": fit, "confirm": confirm, "loop": loop, "stages": stages, "shift": shift, "progress": progress, "check": check, "films": films, "debrief": debrief, "land": land, "advise": advise, "prefs": prefs, "critique": critique}[a.what](a)
