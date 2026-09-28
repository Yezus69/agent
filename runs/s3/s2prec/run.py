import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
from couch.agent.director import ASK, SCHEMA, YES
from couch.agent.s2 import S2

D = Path("runs/s3/s2prec")
TASK = open("runs/d1/task_chomp.txt").read().strip()
KEYS = ("pu", "pv", "tv205", "zc", "geo_visible", "post_visible", "dist", "y")

CHECK = ("A Super Mario 64 frame ({w}x{h}). A magenta ring marks a point that another call proposed as '{target}' for this task: {task}\n"
         "Look at the whole frame, not just the ring. Is the thing inside the ring that specific object? Check that the context the task describes (what it is attached to or next to) "
         "is really visible in this frame, not assumed. Similar-looking objects in other places, and things whose context is not visible, get no. Be strict.")
CHECK2 = ("A Super Mario 64 frame ({w}x{h}). A magenta ring marks a point that another call proposed as '{target}' for this task: {task}\n"
          "Look at the whole frame. Answer yes if the thing inside the ring is that specific object. Answer no if it is a different object, or if the thing the task says it is attached to "
          "or next to is nowhere in this frame. A connection that is hidden or hard to see is fine when that neighbour itself is visible right beside it.")
CHECK3 = ("Two copies of the same Super Mario 64 frame ({w}x{h}). The first is clean. The second has a thin magenta ring around a point that another call proposed as '{target}' for this task: {task}\n"
          "Look at the whole clean frame. Answer yes if the thing at the centre of the ring is that specific object. Answer no if it is a different object, or if the thing the task says it is attached to "
          "or next to is nowhere in this frame. A connection that is hidden or hard to see is fine when that neighbour itself is visible right beside it.")
INV = ("A Super Mario 64 frame ({w}x{h}). List the distinct objects and landmarks you can actually see (at most 8, most salient first), not Mario and not the HUD. "
       "For each give a specific name, what it looks like (shape, colour, size on screen) and what it is attached to or touching, each in a few words, and the pixel at its centre. "
       "Describe only what is visible; do not guess what a partly seen or distant thing is part of.")
INVS = {"type": "object", "additionalProperties": False, "required": ["objects"], "properties": {"objects": {"type": "array", "items": {"type": "object", "additionalProperties": False,
        "required": ["name", "looks", "attached_to", "point"], "properties": {"name": {"type": "string"}, "looks": {"type": "string"}, "attached_to": {"type": "string"}, "point": {"type": "array", "items": {"type": "number"}}}}}}}
PICK = ("You are System 2 of an agent that plays Super Mario 64 through System 1, which brings Mario's feet to a point on the screen and does a verb there: go, jump (arrive by jumping onto something raised), "
        "pound (ground-pound onto it).\nTHE TASK: {task}\nAnother call looked at the current frame WITHOUT knowing the task and listed what is visible:\n{objs}\n"
        "If one listed object is where Mario should go next for the task, give its index and the verb. A wrong choice costs more than none: choose only if its name and look clearly match the specific object "
        "the task names AND the context the task describes (what it is attached to or next to) is itself listed or described. Otherwise index null.")
PICKS = {"type": "object", "additionalProperties": False, "required": ["index", "verb", "why"], "properties": {"index": {"type": ["integer", "null"]}, "verb": {"type": "string", "enum": ["go", "jump", "pound"]}, "why": {"type": "string"}}}


def evalset(seed=0):
    p = D / "evalset.npz"
    if p.exists():
        z = np.load(p)
        return {k: z[k] for k in z.files}
    z, x = np.load(D / "frames.npz"), np.load(D / "ext.npz")
    a = {k: z[k] for k in z.files if k != "frames"}
    hp = np.isfinite(a["point"][:, 0])
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(a["post_visible"] & (a["dist"] < 1500))
    hard = np.flatnonzero(hp & ~a["true"])
    free = ~a["geo_visible"] & ~hp
    pit, rest = np.flatnonzero(free & (a["y"] < 500)), np.flatnonzero(free & (a["y"] >= 500))
    rnd = np.concatenate([rng.choice(pit, 60, replace=False), rng.choice(rest, 60, replace=False)])
    xi = np.sort(rng.choice(len(x["dist"]), min(32, len(x["dist"])), replace=False))
    out = {k: np.concatenate([a[k][pos], x[k][xi], a[k][hard], a[k][rnd]]) for k in KEYS}
    out["set"] = np.array(["P"] * len(pos) + ["X"] * len(xi) + ["H"] * len(hard) + ["R"] * len(rnd))
    out["src"] = np.concatenate([pos, xi, hard, rnd])
    fz, fx = z["frames"], x["frames"]
    out["frames"] = np.concatenate([fz[pos], fx[xi], fz[hard], fz[rnd]])
    np.savez_compressed(p, **out)
    return out


def true(e, i, pt):
    if pt is None or not e["geo_visible"][i] or e["zc"][i] <= 50:
        return False
    s = e["pv"][i] - e["tv205"][i]
    return bool(abs(pt[0] - e["pu"][i]) <= max(8, 0.35 * s) and e["tv205"][i] - max(10, 0.5 * s) <= pt[1] <= e["pv"][i] + max(6, 0.2 * s))


def point(a, scale):
    if isinstance(a, dict) and isinstance(a.get("point"), list) and len(a["point"]) == 2:
        return [float(a["point"][0]) / scale, float(a["point"][1]) / scale]
    return None


def ring(frame, pt, scale=2, r=18, t=3):
    f = cv2.resize(frame, (frame.shape[1] * scale, frame.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    cv2.circle(f, (int(round(pt[0] * scale)), int(round(pt[1] * scale))), r, (255, 0, 255), t)
    return f


def one(v, s2, f):
    h, w = f.shape[:2]
    t0 = time.time()
    if v in ("V0", "V0b", "V2"):
        a = s2.ask(ASK.format(task=TASK, notes="", w=w * 2, h=h * 2), [f], schema=SCHEMA, effort="medium" if v == "V2" else None).result()
        return {"answer": a, "point": point(a, 2), "secs": time.time() - t0}
    if v == "V3":
        big = cv2.resize(f, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)
        a = s2.ask(ASK.format(task=TASK, notes="", w=w * 3, h=h * 3), [big], schema=SCHEMA, scale=1).result()
        return {"answer": a, "point": point(a, 3), "secs": time.time() - t0}
    if v == "V4":
        inv = s2.ask(INV.format(w=w * 2, h=h * 2), [f], schema=INVS).result()
        objs = (inv or {}).get("objects") or []
        t1 = time.time()
        txt = "\n".join(f"{k}: {o.get('name')} | looks: {o.get('looks')} | attached to/touching: {o.get('attached_to')}" for k, o in enumerate(objs)) or "(nothing listed)"
        a = s2.ask(PICK.format(task=TASK, objs=txt), [], schema=PICKS).result()
        k = (a or {}).get("index")
        pt = point(objs[k], 2) if isinstance(k, int) and 0 <= k < len(objs) else None
        return {"inventory": inv, "answer": a, "point": pt, "secs": time.time() - t0, "secs_inv": t1 - t0}
    raise ValueError(v)


def main(v, limit=10 ** 9):
    e = evalset()
    out = D / "out" / f"{v}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = {json.loads(l)["i"] for l in open(out)} if out.exists() else set()
    order = [int(i) for i in np.random.default_rng(1).permutation(len(e["set"])) if int(i) not in done]
    base = {r["i"]: r for r in map(json.loads, open(D / "out" / ("V0b.jsonl" if v == "V1b2" else "V0.jsonl")))} if v in ("V1", "V1b", "V1b2", "V1c") else {}
    if v in ("V1", "V1b", "V1b2", "V1c"):
        order = [i for i in order if i in base]
    order = order[:limit]
    s2 = S2(log=str(D / "out" / f"{v}_s2.jsonl"), workers=8)

    def job(i):
        f = e["frames"][i]
        if v in ("V1", "V1b", "V1b2", "V1c"):
            r = dict(base[i])
            if r["point"] is not None:
                h, w = f.shape[:2]
                t0 = time.time()
                q = {"V1": CHECK, "V1b": CHECK2, "V1b2": CHECK2, "V1c": CHECK3}[v].format(w=w * 2, h=h * 2, target=(r["answer"] or {}).get("target"), task=TASK)
                ims = [cv2.resize(f, (w * 2, h * 2), interpolation=cv2.INTER_NEAREST), ring(f, r["point"], r=30, t=2)] if v == "V1c" else [ring(f, r["point"])]
                c = s2.ask(q, ims, schema=YES, scale=1).result()
                dt = time.time() - t0
                r |= {"check": c, "check_secs": dt, "secs": r["secs"] + dt, "point": r["point"] if isinstance(c, dict) and c.get("yes") is True else None}
        else:
            r = one(v, s2, f) | {"i": i}
        return r | {"set": str(e["set"][i]), "true": true(e, i, r["point"])}

    with ThreadPoolExecutor(8) as ex, open(out, "a") as fh:
        for n, r in enumerate(ex.map(job, order)):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if n % 25 == 0:
                print(v, n, len(order), s2.stats(), flush=True)
    print(v, "done", s2.stats(), flush=True)
    s2.close()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9)
