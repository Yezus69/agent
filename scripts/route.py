import argparse
import collections
import glob
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.player import program, schema as pschema
from couch.agent.scorer import ROW
from couch.configs import load

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
FACTORS = [25] + [2] * len(BUTTONS)
OUT = Path("/home/yezus/agent/runs/s4")
KEYS = ("id", "phrase", "variants", "expect", "program", "cycles", "timeout_s")
LOST, ROWS, COLS = 600, 6, 10
HANDS = ("HOW YOUR BODIES USE THE CHAIN (without you): after entering the course a body heads for waypoint 1. A small pointer network, distilled from "
         "the local vision model's answers on earlier play, points on every fresh frame at the place named by the current waypoint's phrase (or one of "
         "its variants, chosen by a bandit that keeps the variants that get reached), and the body walks there. The local vision model looks at a fresh "
         "frame every 3 s and says whether Mario is at the current or the next waypoint; a second look 1 s later must agree, and only then does the body "
         "head for the next waypoint. A waypoint whose timeout runs out is tried again from wherever the body is. A waypoint with a program holds the "
         "body there and fires the program once the vision model says Mario stands on top of the place. When a body has spent longer on a waypoint "
         "than its own measured cost of coming back to it, it may run the restart program and re-enter. A death or an exit from the course restarts "
         "the chain at waypoint 1 after the next entry. Your bodies also sense on their own when Mario is hurt (HIT) and when a life ends in a death "
         "(DEATH); these are their own senses, not the game's memory.")
LOOK = ("FRAMES OF YOUR OWN BODIES (attached, two sheets, one life per row, {cols} frames per row spread evenly over the row's span, the band above each "
        "frame gives the row, the seconds since the row's start, and HIT or DEATH when the body sensed one since the previous frame; the small yellow "
        "circle is where the pointer was sending the body at that frame, no circle: it pointed nowhere).\n"
        "Sheet 1 (rows L1..): lives that reached their deepest confirmed waypoint and then did not confirm the next one for more than {lost} s. Each "
        "row starts at the moment the deepest waypoint was confirmed and ends when that life ended (or {cap} s later).\n{lrows}\n"
        "Sheet 2 (rows P1..): visits to a waypoint with a program (the place where the move is done): each row ends when the body left that "
        "waypoint, whether by a confirmation, a death or the end of the life, and shows the last {cap} s of the visit at most; the band counts seconds "
        "since the body began the waypoint.\n{prows}\n"
        "Some confirmations may be false: judge from the frames where each body really was.")
FIELDS = ("For each waypoint: id; phrase, ONE visually distinguishable destination as it looks on the screen AND the observable relation that completes "
          "it (such as feet on top of a platform, at the foot of a staircase), never a direction or unbounded terrain; variants, 1-3 other ways to say "
          "the same destination; expect, what the screen shows when the waypoint is reached and its program worked; program, the move to do there (an "
          "empty list when there is none); cycles, how many times in a row to run the program (1-8); timeout_s, the seconds a body may take from the "
          "previous waypoint before the attempt counts as failed (20-60). A program is up to 16 steps, each a stick direction as the controls of the "
          "brief define it (up = forward, away from the camera), a tilt (full or half), the buttons held during the step, and a duration in ticks of "
          "0.1 s (total at most 100 per cycle). Buttons listed in a step are held down for the whole step and the game counts that as ONE press; the "
          "same button in consecutive steps stays held; to press again put a step without it in between (ticks 1). restart: the program that exits "
          "the course through the game's pause menu.")
TASK = ("REVISE THE CHAIN for the same objective from what your bodies did. Keep the id of every waypoint you keep (the bodies' learned statistics "
        "are keyed by id) and keep their order; you may remove a waypoint that does not help, but keep the last one; you may add up to 3 new "
        "waypoints anywhere, each with a new unique id, for instance an approach waypoint, or one whose phrase names the right moment as it looks on "
        "the screen (such as approach the stake when the Chain Chomp has lunged away from it). Every waypoint must be a large, distinct thing that is "
        "visible on the screen from where a body stands at the previous waypoint. You may rewrite any phrase, variants, expect, timeout and program, "
        "including the move at the program waypoint and the restart program. " + FIELDS + " rationale: one paragraph, what you saw in the frames "
        "and the counts, and why each change. Answer JSON only.")


def shape(n):
    step = pschema(BUTTONS)["properties"]["action"]["properties"]["program"]
    wp = {"type": "object", "properties": {"id": {"type": "string"}, "phrase": {"type": "string"}, "variants": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3}, "expect": {"type": "string"},
                                           "program": step | {"maxItems": 16}, "cycles": {"type": "integer"}, "timeout_s": {"type": "number"}},
          "required": list(KEYS), "additionalProperties": False}
    return {"type": "object", "properties": {"objective": {"type": "string"}, "waypoints": {"type": "array", "items": wp, "minItems": 2, "maxItems": n + 3}, "restart": step | {"minItems": 1, "maxItems": 16},
                                             "rationale": {"type": "string"}},
            "required": ["objective", "waypoints", "restart", "rationale"], "additionalProperties": False}


def validate(old, new):
    ids, was = [w["id"] for w in new["waypoints"]], [w["id"] for w in old["waypoints"]]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate waypoint ids {ids}")
    kept = [i for i in ids if i in was]
    if kept != [i for i in was if i in ids]:
        raise ValueError(f"old ids {was} not kept in order: {ids}")
    if ids[-1] != was[-1]:
        raise ValueError(f"last waypoint {was[-1]} not kept last: {ids}")
    added = [i for i in ids if i not in was]
    if len(added) > 3:
        raise ValueError(f"{len(added)} waypoints added")
    if not new.get("restart") or not len(program(new["restart"], BUTTONS, FACTORS)):
        raise ValueError("no restart program")
    for w in new["waypoints"]:
        if not str(w.get("phrase") or "").strip():
            raise ValueError(f"waypoint {w['id']} has no phrase")
        program(w.get("program") or [], BUTTONS, FACTORS)
    return added, [i for i in was if i not in ids]


def spells(run, since):
    rows = [json.loads(l) for l in open(run / "chain.jsonl")]
    ev = [json.loads(l) for l in open(run / "events.jsonl")] if (run / "events.jsonl").exists() else []
    end = max([r["tick"] for r in rows] + [0])
    cur, out, lives, life = {}, [], [], {}

    def close(b, t, how):
        s = cur.pop(b, None)
        if s is not None:
            out.append(s | {"t1": t, "end": how})
            life.get(b, {"spells": []})["spells"].append(out[-1])

    for r in rows:
        b, t, k = r["env"], r["tick"], r["kind"]
        if k == "enter":
            close(b, t, "enter")
            if b in life:
                lives.append(life.pop(b) | {"t1": t, "end": "enter"})
            life[b] = {"env": b, "t0": t, "spells": []}
        elif k == "draw" and b in life:
            close(b, t, "redraw")
            cur[b] = {"env": b, "wp": r["wp"], "t0": t, "restarts": 0}
        elif k == "advance":
            close(b, t, "advance")
        elif k in ("timeout", "timeout_advance"):
            close(b, t, "timeout")
        elif k == "restart" and b in cur:
            cur[b]["restarts"] += 1
        elif k == "leave":
            close(b, t, "leave:" + str(r.get("why")))
            if b in life:
                lives.append(life.pop(b) | {"t1": t, "end": str(r.get("why"))})
    for b in list(cur):
        close(b, end, "censored")
    lives += [l | {"t1": end, "end": "censored"} for l in life.values()]
    sense = collections.defaultdict(list)
    for e in ev:
        if e["kind"] in ("hit", "death"):
            sense[e["env"]].append((e["tick"], e["kind"]))
    for s in out:
        s["deaths"] = sum(s["t0"] <= t < s["t1"] + 20 and k == "death" for t, k in sense[s["env"]])
    return [s for s in out if s["t0"] >= since], [l for l in lives if l["t0"] >= since], sense, end


def counts(sp, chain):
    lines = []
    for w in chain["waypoints"]:
        mine = [s for s in sp if s["wp"] == w["id"]]
        c = collections.Counter(s["end"] for s in mine)
        reach = [(s["t1"] - s["t0"]) / 10 for s in mine if s["end"] == "advance"]
        leave = sum(v for k, v in c.items() if k.startswith("leave"))
        lines.append(f"- {w['id']}: pursued {len(mine)} times; confirmed reached {c['advance']}" + (f" (median {np.median(reach):.0f} s)" if reach else "") +
                     f"; timed out (tried again) {c['timeout']}; deaths while on it {sum(s['deaths'] for s in mine)}; lives that ended while on it {leave}; restart programs run on it {sum(s['restarts'] for s in mine)}")
    return "\n".join(lines)


def lost(lives, ids):
    out = []
    for l in lives:
        adv = [s for s in l["spells"] if s["end"] == "advance" and s["wp"] in ids]
        if not adv:
            continue
        d = max(adv, key=lambda s: (ids.index(s["wp"]), -s["t1"]))
        k = ids.index(d["wp"])
        if k + 1 < len(ids) and l["t1"] - d["t1"] > LOST:
            after = [s for s in l["spells"] if s["t0"] >= d["t1"]]
            out.append({"env": l["env"], "t0": d["t1"], "t1": l["t1"], "reached": d["wp"], "next": ids[k + 1], "depth": k, "end": l["end"],
                        "timeouts": sum(s["end"] == "timeout" for s in after), "deaths": sum(s["deaths"] for s in after)})
    return out


def visits(lives, chain, run):
    prog = {w["id"] for w in chain["waypoints"] if w.get("program")}
    asks = collections.defaultdict(list)
    if (run / "ontop_raw.jsonl").exists():
        for line in open(run / "ontop_raw.jsonl"):
            r = json.loads(line)
            key = json.loads(r["key"]).get("ontop", "")
            if ":" in key:
                b, t = map(int, key.split(":")[:2])
                asks[b].append((t, bool((r.get("answer") or {}).get("yes"))))
    out = []
    for l in lives:
        for s in l["spells"]:
            if s["wp"] not in prog:
                continue
            if out and out[-1]["env"] == s["env"] and out[-1]["wp"] == s["wp"] and out[-1]["t1"] == s["t0"]:
                out[-1] |= {"t1": s["t1"], "end": s["end"], "deaths": out[-1]["deaths"] + s["deaths"], "tries": out[-1]["tries"] + 1}
            else:
                out.append(dict(s) | {"tries": 1})
    for v in out:
        mine = [a for a in asks[v["env"]] if v["t0"] <= a[0] <= v["t1"]]
        v["asks"], v["yes"] = len(mine), sum(y for _, y in mine)
    return out


def spread(cands, k, key):
    cands = sorted(cands, key=key)
    if len(cands) <= k:
        return cands
    return [cands[i] for i in np.linspace(0, len(cands) - 1, k).round().astype(int)]


class Film:
    def __init__(self, run):
        self.files = collections.defaultdict(list)
        for f in sorted(glob.glob(str(run / "episodes" / "e*_*.npz"))):
            z = np.load(f)
            t = z["tick"]
            if len(t):
                self.files[int(Path(f).name[1:3])].append((int(t[0]), int(t[-1]), f))

    def frame(self, b, t):
        for t0, t1, f in self.files[b]:
            if t0 <= t <= t1 + 10:
                z = np.load(f)
                ticks, k = z["tick"], int(np.searchsorted(z["tick"], t, side="right")) - 1
                if k >= 0 and t - ticks[k] <= 10:
                    off = z["off"]
                    return cv2.imdecode(z["jpg"][off[k]:off[k + 1]], cv2.IMREAD_COLOR), int(ticks[k])
        return None, t


def goals(run, n):
    plan = np.fromfile(run / "plan.bin", ROW)
    plan = plan[:len(plan) // n * n].reshape(-1, n)
    return {int(r["tick"][0]): r for r in plan}


def sheet(film, plan, rows, sense, path, tag, cap, tail=False):
    out = []
    for j, r in enumerate(rows):
        a = max(r["t0"], r["t1"] - cap) if tail else r["t0"]
        span = min(r["t1"], a + cap) - a
        ticks = [a + int(round(span * k / (COLS - 1))) for k in range(COLS)]
        tiles, prev = [], a - 1
        for tk in ticks:
            im, at = film.frame(r["env"], tk)
            im = cv2.resize(im, (256, 192)) if im is not None else np.zeros((192, 256, 3), np.uint8)
            g = plan.get(at)
            if g is not None and g["i"][r["env"]] >= 0:
                cv2.circle(im, (int(g["gx"][r["env"]] * 0.8), int(g["gy"][r["env"]] * 0.8)), 5, (0, 255, 255), 2)
            got = {k for t, k in sense[r["env"]] if prev < t <= tk}
            band = np.zeros((16, 256, 3), np.uint8)
            band[:] = (0, 0, 160) if "death" in got else (0, 90, 160) if "hit" in got else (0, 0, 0)
            cv2.putText(band, f"{tag}{j + 1} +{(tk - r['t0']) / 10:.0f}s " + " ".join(sorted(k.upper() for k in got)), (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
            tiles.append(np.vstack([band, im]))
            prev = tk
        out.append(np.hstack(tiles))
    if not out:
        out = [np.zeros((208, 256 * COLS, 3), np.uint8)]
    cv2.imwrite(str(path), np.vstack(out), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return path


def version(here):
    have = [int(p.stem.split("_v")[1]) for p in here.glob("chain_v*.json") if p.stem.split("_v")[1].isdigit()]
    return max(have + [1]) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reflect", required=True)
    ap.add_argument("--since", type=int, default=0)
    ap.add_argument("--chain", default=str(OUT / "chain.json"))
    ap.add_argument("--model", default="gpt-6.1-sol")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--dry", type=int, default=0)
    ap.add_argument("--install", type=int, default=0)
    ap.add_argument("--cap", type=float, default=120.0)
    a = ap.parse_args()
    run, here = Path(a.reflect), OUT / "route"
    here.mkdir(parents=True, exist_ok=True)
    v = version(here)
    vdir = here / f"v{v}"
    vdir.mkdir(exist_ok=True)
    chain = json.loads(Path(a.chain).read_text())
    ids = [w["id"] for w in chain["waypoints"]]
    n = len(json.loads((run / "chain_state.json").read_text())["k"])
    sp, lives, sense, end = spells(run, a.since)
    L = lost(lives, ids)
    deep, lrows = sorted({x["depth"] for x in L}, reverse=True), []
    for j, d in enumerate(deep):
        lrows += spread([y for y in L if y["depth"] == d], max(1, (ROWS - len(lrows)) // (len(deep) - j)), lambda y: y["t0"])
    P = visits(lives, chain, run)
    prows = spread(P, ROWS, lambda s: s["t0"])
    film, plan, cap = Film(run), goals(run, n), int(a.cap * 10)
    sheets = [sheet(film, plan, lrows, sense, vdir / "sheet_lost.jpg", "L", cap), sheet(film, plan, prows, sense, vdir / "sheet_post.jpg", "P", cap, tail=True)]
    ltxt = "\n".join(f"L{j + 1}: confirmed {x['reached']} at +0 s, then did not confirm {x['next']} for {(x['t1'] - x['t0']) / 10:.0f} s ({x['timeouts']} timeouts, {x['deaths']} deaths); the life ended by {x['end']}" for j, x in enumerate(lrows))
    ptxt = "\n".join(f"P{j + 1}: {s['wp']} pursued for {(s['t1'] - s['t0']) / 10:.0f} s over {s['tries']} tries, ended by {s['end']}, deaths {s['deaths']}, on-top asks {s['asks']} (yes {s['yes']})" for j, s in enumerate(prows))
    current = {"objective": chain["objective"], "waypoints": [{k: w.get(k) for k in KEYS} for w in chain["waypoints"]], "restart": chain.get("restart")}
    own = (f"- window: ticks {a.since}..{end} ({(end - a.since) / 36000:.2f} h of play), {n} bodies, {len(lives)} course lives, "
           f"lives ended by: {dict(collections.Counter(l['end'] for l in lives))}\n{counts(sp, chain)}")
    text = (f"{load('sm64')['brief'].strip()}\n\n{HANDS}\n\nCURRENT CHAIN (written by you earlier from your own play):\n{json.dumps(current, indent=1)}\n\n"
            f"WHAT YOUR BODIES DID WITH IT (own counts from the run logs):\n{own}\n\n{LOOK.format(cols=COLS, lost=LOST // 10, cap=int(a.cap), lrows=ltxt, prows=ptxt)}\n\n{TASK}")
    (vdir / "prompt.txt").write_text(text)
    (vdir / "rows.json").write_text(json.dumps({"run": str(run), "since": a.since, "lost": lrows, "visits": prows, "n_lost": len(L), "n_visits": len(P)}, indent=1))
    print(json.dumps({"v": v, "prompt_chars": len(text), "lost_lives": len(L), "lost_rows": len(lrows), "visits": len(P), "visit_rows": len(prows), "sheets": [str(s) for s in sheets]}), flush=True)
    if a.dry:
        return
    from couch.agent.s2 import S2
    s2 = S2(model=a.model, effort=a.effort, workers=1, limit=1, timeout=1200.0, log=str(vdir / "s2_raw.jsonl"), max_weekly=93)
    try:
        before, t0 = s2.meter(), time.time()
        ans = s2.ask(text, sheets, schema=shape(len(ids)), key=f"s4-reflect-v{v}", scale=1).result()
        after = s2.meter()
    finally:
        s2.close()
    row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "model": a.model, "effort": a.effort, "weekly_before": before, "weekly_after": after, "secs": round(time.time() - t0, 1), "answer": ans}
    (vdir / "answer.json").write_text(json.dumps(row, indent=1))
    print(json.dumps({k: row[k] for k in ("weekly_before", "weekly_after", "secs")}), flush=True)
    added, removed = validate(chain, ans)
    new = {"objective": ans["objective"], "restart": ans["restart"], "waypoints": [w | {"program": w["program"] or None} for w in ans["waypoints"]], "written": row["time"],
           "source": "thinker", "model": a.model, "previous": a.chain, "evidence": [str(run)], "since": a.since, "prompt": str(vdir / "prompt.txt"), "added": added, "removed": removed}
    path = here / f"chain_v{v}.json"
    path.write_text(json.dumps(new, indent=1))
    (here / f"rationale_v{v}.txt").write_text(ans["rationale"].strip() + "\n")
    print("added", added, "removed", removed, "->", path, flush=True)
    if a.install:
        if not (here / "chain_v1.json").exists():
            shutil.copy(a.chain, here / "chain_v1.json")
        shutil.copy(path, Path(a.chain).with_suffix(".tmp"))
        os.replace(Path(a.chain).with_suffix(".tmp"), a.chain)
        print("installed", a.chain, flush=True)


if __name__ == "__main__":
    main()
