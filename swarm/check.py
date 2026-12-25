"""Before a claim is believed or a long run is started: three houses try to break it, each alone, from the raw records; what one finds, another has to reproduce.
Before an idea is called new: three houses look for the work that already did it; what one finds, another has to open and read.
Only what was reproduced is reported. Nobody votes and nobody is asked for an opinion."""
import json
import os
import re
import time

from . import minds

HERE = os.path.dirname(os.path.abspath(__file__))
FORM = '[{"what": "one sentence, plain", "proof": "the command you ran and the lines of its output that show it, or file:line and what stands there", "weight": "breaks the claim | weakens it | small"}]'


WORK = '[{"work": "authors, title, year", "link": "where you read it", "says": "one or two sentences copied from it word for word", "does": "which part of the idea it already does", "left": "what of the idea it does not do", "weight": "the same idea | most of it | a part"}]'


def _all(jobs, minutes, net=False):
    """jobs: [(house, room, text, log, reads)] at once -> their json lists, None where nothing came"""
    ps = [minds.start(h, r, t, l, read=[HERE, *reads], net=net) for h, r, t, l, reads in jobs]
    end, out = time.time() + minutes * 60, []
    for p, (h, r, *_) in zip(ps, jobs):
        try:
            p.wait(max(1, end - time.time()))
        except Exception:
            minds.stop(p)
        try:
            out.append(json.load(open(r + "/answer.json")))
        except (OSError, ValueError):
            out.append(None)
    return out


def _again(first, houses, folder, minutes, ask, needs, reads=(), net=False):
    """What one house found goes to another that has answered in time, each time to the next one. ask: (room, points) -> the words for it. -> ([(house, point)], the points with the other's verdict)"""
    found = [(h, f) for h, fs in zip(houses, first) for f in (fs or []) if isinstance(f, dict) and all(f.get(k) for k in needs)]
    jobs, given = [], []
    awake = [h for h, fs in zip(houses, first) if fs is not None]
    for who in houses:
        theirs = [f for w, f in found if w == who]
        others = [h for h in awake if h != who] or [h for h in houses if h != who]
        h = min(others, key=lambda h: (sum(g[0] == h for g in given), (houses.index(h) - houses.index(who)) % len(houses)))
        if theirs:
            room = f"{folder}/rooms/{h}-on-{who}"
            os.makedirs(room, exist_ok=True)
            jobs.append((h, room, ask(room, theirs), f"{folder}/logs/{h}-on-{who}.jsonl", reads)), given.append((h, who, theirs))
    second, rows = _all(jobs, minutes, net) if jobs else [], []
    for (by, who, theirs), verdicts in zip(given, second):
        for i, f in enumerate(theirs):
            v = verdicts[i] if verdicts and i < len(verdicts) and isinstance(verdicts[i], dict) else {}
            rows.append(dict(f, found_by=who, again_by=by, holds=v.get("holds"), why=v.get("why", "no answer"), weight=v.get("weight", f.get("weight", "?"))))
    return found, rows


def new(idea, folder, houses=("claude", "codex", "gemini"), minutes=12):
    """Is it new? What the houses do not find proves nothing; what they find and another has read ends the word."""
    rooms = [f"{folder}/rooms/{h}" for h in houses]
    for d in (*rooms, folder + "/logs"):
        os.makedirs(d, exist_ok=True)
    ask = lambda room: f"""Somebody believes the idea below is new and wants to spend weeks on it. Find the work that already did it, under whatever name.

# The idea

{idea}

You are alone; nobody else's opinion will reach you. Search the web widely: papers, theses, blog posts, code; old work as well as the last months; other fields that have the same problem under other words. Open what looks close and read the part that matters, not only the summary. For each work copy the sentences that show it. The idea is to be judged by what it does, not by its words. A made-up or misread source costs more than a missed one; if nothing comes close, say so with an empty list. Send nothing about who asks or what for: search with general words only.

Work in {room}. You have {minutes} minutes in all and are stopped after that: write answer.json there as soon as you have read one work, and write it anew with each further one; at most five, the closest first, in this form:
{WORK}
Then answer with the one word: written."""
    first = _all([(h, r, ask(r), f"{folder}/logs/{h}.jsonl", ()) for h, r in zip(houses, rooms)], minutes, net=True)
    again = lambda room, theirs: f"""Somebody believes the idea below is new. A reviewer names works that already did it, or a part of it. Do not trust the reviewer: sources get invented and misread. Open each one yourself and read.

# The idea

{idea}

# What the reviewer says

{json.dumps(theirs, indent=1)}

Work in {room}. You have {minutes} minutes in all and are stopped after that: write answer.json there after the first work, and anew after each further one: a list with one entry for each work, in the same order: {{"holds": true or false (it exists, the copied sentences stand in it, and it does what the reviewer says), "why": "what you read, and where", "weight": "the same idea | most of it | a part"}}. Then answer with the one word: written."""
    found, rows = _again(first, houses, folder, minutes, again, ("work", "link", "says"), net=True)
    rows.sort(key=lambda r: (r["holds"] is not True, 0 if "same" in str(r["weight"]) else 1 if "most" in str(r["weight"]) else 2))
    json.dump(dict(idea=idea, answered={h: a is not None for h, a in zip(houses, first)}, rows=rows), open(folder + "/result.json", "w"), indent=1)
    good = [r for r in rows if r["holds"] is True]
    out = [f"{sum(a is not None for a in first)} of {len(houses)} searchers answered; {len(found)} works named, {len(good)} read and confirmed by another house, {sum(r['holds'] is False for r in rows)} struck out."]
    out += [f"\n{r['weight'].upper()} (found by {r['found_by']}, read by {r['again_by']}): {r['work']}  {r['link']}\n  it says: {r['says'][:400]}\n  already does: {str(r.get('does'))[:300]}\n  does not do: {str(r.get('left'))[:300]}" for r in good]
    out += [f"\nSTRUCK OUT by {r['again_by']}: {r['work']}  {r['link']}\n  {str(r['why'])[:300]}" for r in rows if r["holds"] is False]
    out += [f"\nNOT READ AGAIN: {r['work']}  {r['link']}\n  {str(r.get('does'))[:300]}" for r in rows if r["holds"] is None]
    text = "\n".join(out)
    open(folder + "/result.md", "w").write(text + "\n")
    return text


def check(claim, reads, folder, houses=("claude", "codex", "gemini"), minutes=12):
    rooms = [f"{folder}/rooms/{h}" for h in houses]
    for d in (*rooms, folder + "/logs"):
        os.makedirs(d, exist_ok=True)
    where = "\n".join(f"- {r}" for r in reads)
    ask = lambda room: f"""Somebody is about to believe the claim below, or to spend days of work and card time on it. Find out what is wrong with it before that happens.

# The claim

{claim}

# Where the evidence lies (you can read it, not change it)

{where}

You are alone; nobody else's opinion will reach you. Open the raw records and the code, not the summaries. Recompute the numbers that carry the claim. Look for: a number that does not come out; a comparison that is not like with like; the answer leaking into the question; a count named for the wrong thing; a result that is noise or the best of many; code that does not do what is said. If the claim stands, say so with an empty list: a made-up fault costs as much as a missed one. Only what you can prove from the files counts.

Work in {room} (no graphics card, at most 4 threads and 16 GB). You have {minutes} minutes in all and are stopped after that: write answer.json there as soon as you have proved one thing, and write it anew with each further one; at most five findings, the weightiest first, in this form:
{FORM}
Then answer with the one word: written."""
    first = _all([(h, r, ask(r), f"{folder}/logs/{h}.jsonl", reads) for h, r in zip(houses, rooms)], minutes)
    again = lambda room, theirs: f"""Another reviewer says the following about a claim. Do not trust it: reviewers invent faults. Reproduce each point yourself from the files, or show that it is not so.

# The claim

{claim}

# The files (you can read them, not change them)

{where}

# What the reviewer says

{json.dumps(theirs, indent=1)}

Work in {room} (no graphics card, at most 4 threads and 16 GB). You have {minutes} minutes in all and are stopped after that: write answer.json there after the first point, and anew after each further one: a list with one entry for each point, in the same order: {{"holds": true or false, "why": "what you ran and what came out", "weight": "breaks the claim | weakens it | small"}}. Then answer with the one word: written."""
    found, rows = _again(first, houses, folder, minutes, again, ("what", "proof"), reads)
    order = lambda r: (r["holds"] is not True, 0 if re.search("break", str(r["weight"])) else 1 if re.search("weak", str(r["weight"])) else 2)
    rows.sort(key=order)
    json.dump(dict(claim=claim, answered={h: a is not None for h, a in zip(houses, first)}, rows=rows), open(folder + "/result.json", "w"), indent=1)
    good = [r for r in rows if r["holds"] is True]
    out = [f"{sum(a is not None for a in first)} of {len(houses)} reviewers answered; {len(found)} points raised, {len(good)} reproduced by another house, {sum(r['holds'] is False for r in rows)} refuted."]
    out += [f"\n{r['weight'].upper()} (found by {r['found_by']}, reproduced by {r['again_by']}): {r['what']}\n  proof: {r['proof'][:500]}\n  again: {str(r['why'])[:300]}" for r in good]
    out += [f"\nNOT SO (said by {r['found_by']}, refuted by {r['again_by']}): {r['what']}\n  {str(r['why'])[:300]}" for r in rows if r["holds"] is False]
    out += [f"\nOPEN (found by {r['found_by']}, {r['again_by']} did not get to it): {r['what']}\n  proof: {r['proof'][:500]}" for r in rows if r["holds"] is None]
    text = "\n".join(out)
    open(folder + "/result.md", "w").write(text + "\n")
    return text
