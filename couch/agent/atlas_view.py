import heapq
import math
import threading
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from couch.agent.map3d import HARM, Pick

KINDS = ("place", "click", "entity", "relation", "frontier")
RELATIONS = ("on_top", "beside", "away")
F12, F14 = ImageFont.load_default(12), ImageFont.load_default(14)
BG, INK, DIM, PATCH, PLACE = (28, 28, 32), (235, 235, 235), (150, 150, 160), (110, 110, 122), (235, 235, 235)
HERE, GOAL, OPEN = (255, 80, 255), (255, 205, 40), (250, 230, 90)
WALK, MIXED, NEVER, RESET, ALIGN, GUESS = (90, 220, 120), (240, 165, 60), (230, 70, 70), (125, 125, 125), (80, 200, 255), (150, 150, 170)
TW, TH, GX, GY, M, HEAD, FOOT = 160, 120, 110, 80, 24, 30, 64
STYLE = {"walk": "solid arrow", "never": "red dashed arrow", "reset": "grey dotted arrow", "verified": "cyan dashed line, no arrowhead",
         "candidate": "grey dotted line, no arrowhead", "unexplored": "yellow F box on the card"}
FILMS = {}
PLAY = ("ATLAS: after the 4 frames come images of your own map of this game, built only from what your bodies saw. The first is the PLACE GRAPH. "
        "Each card is a node (N ids) with the view a body had when it first got there: a patch is one stretch of play the map holds as one piece of "
        "3-D; a place (white border) is one you or the judge named, and it lies inside the patch named after 'in'. Under each picture: how many "
        "visits and how long ago the last one was, tries started there, harm suffered there out of the time exposed, and 'open', the number of "
        "unexplored connections leading out. Solid arrows (T ids) are TRAVERSALS your bodies really made, labelled with how many times, the median "
        "time and failed tries; only traversals are known ways to get somewhere, a red dashed arrow was tried and never made, and a grey dotted arrow "
        "is a respawn after a death, not a way. Dashed lines without arrowheads (A ids) are ALIGNMENTS: the 3-D shapes of two patches matched, so they "
        "are probably the same spot seen twice; an alignment is not a way to walk, and a grey dotted one is an unconfirmed guess (unc = how far the "
        "match may be off). The map knows distances and directions only inside a patch, so where the cards sit on the image means nothing. A magenta "
        "HERE badge shows where this body probably is (several badges with weights when the map is not sure); a gold border marks the current goal; "
        "yellow F boxes are unexplored connections. The next images are PANELS (P ids): a top-down view of one patch on the left (brighter is higher, "
        "dotted cells hold several layers such as a walkway over a path, red tint is where harm happened, magenta is this body, E ids are tracked "
        "things) beside a view a body saw there on the right; the last image shows, for the goal or current node, the frames before each arrival, "
        "oldest first. The text under ATLAS lists the same nodes and connections. Map answers, in action kind with id: place, id a node (the hands "
        "head there along traversals); click, id a panel with x and y on that panel image (0-1000, 0 0 top left) and surface only when the point holds "
        "several layers (an unclear click is answered with the layers there, so choose one next time); entity, id an E id (go to that thing); "
        "relation, id an E id with relation on_top, beside or away; frontier, id an F id (go and explore that connection). Keep using go, program "
        "and edge for what is on the screen now; use map answers to go beyond it, to return somewhere remembered, or to explore.")
COACH = ("ATLAS (the last sheet and the list below): your own map built from your bodies' frames. Cards (N ids) are patches, stretches of play the "
         "map holds as one piece of 3-D, and places you named inside them; solid arrows (T ids) are traversals your bodies really made (times, "
         "median time, failed tries) and are the only known ways; red dashed arrows were tried and never made; grey dotted arrows are respawns "
         "after deaths, not ways; dashed lines without arrowheads (A ids) are alignments, two patches whose 3-D shape matched and are probably "
         "the same spot, never a way to walk (grey dotted: unconfirmed); F ids are unexplored connections; HERE badges carry each body's number "
         "and how sure the map is. Positions are known only inside a patch. In bodies you may give a body a map goal instead of wp or phrase: "
         "map, an N id (go to that place), an F id (explore that connection) or an E id (go to that thing, with relation on_top, beside or away, "
         "or null); leave map null otherwise.")


def frame(ref):
    ref = str(ref or "")
    path, _, at = ref.rpartition(":")
    try:
        if path.endswith(".npz"):
            if path not in FILMS:
                if len(FILMS) >= 4:
                    FILMS.pop(next(iter(FILMS)))
                z = np.load(path)
                FILMS[path] = (z["film_off"], z["film_jpg"])
            off, jpg = FILMS[path]
            i = int("".join(c for c in at if c.isdigit()))
            return np.ascontiguousarray(cv2.imdecode(jpg[off[i]:off[i + 1]], cv2.IMREAD_COLOR)[..., ::-1])
        im = cv2.imread(ref, cv2.IMREAD_COLOR) if ref else None
        return None if im is None else np.ascontiguousarray(im[..., ::-1])
    except (OSError, KeyError, ValueError, IndexError, TypeError, cv2.error):
        return None


def picture(rgb, w, h):
    if rgb is None:
        im = Image.new("RGB", (w, h), (64, 64, 70))
        ImageDraw.Draw(im).text((w // 2, h // 2), "no frame", fill=DIM, font=F12, anchor="mm")
        return im
    return Image.fromarray(cv2.resize(np.ascontiguousarray(rgb), (w, h), interpolation=cv2.INTER_AREA))


def span(t, hz):
    return "-" if t is None else f"{t / hz:.0f} s" if hz else f"{t:.0f} ticks"


def rate(m, kf):
    if m.params.get("tick_s"):
        return 1 / m.params["tick_s"]
    by = defaultdict(list)
    for e in kf.values():
        c = (e.get("times") or {}).get("capture")
        if c is not None:
            by[e["body"]].append((e["tick"], float(c)))
    q = [(t1 - t0) / (c1 - c0) for v in by.values() for (t0, c0), (t1, c1) in zip(sorted(v), sorted(v)[1:]) if c1 > c0]
    return float(np.median(q)) if q else None


def stroke(d, pts, col, w=2, dash=None):
    P = np.asarray(pts, float)
    if len(P) < 2:
        return
    if dash is None:
        d.line([tuple(p) for p in P], fill=col, width=w)
        return
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.arange(0, s[-1], 2.0)
    Q = np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)
    for a, b, on in zip(Q[:-1], Q[1:], (t % sum(dash)) < dash[0]):
        if on:
            d.line([tuple(a), tuple(b)], fill=col, width=w)


def head(d, P, col):
    p1, p0 = np.asarray(P[-1], float), np.asarray(P[max(0, len(P) - 4)], float)
    u = (p1 - p0) / max(float(np.linalg.norm(p1 - p0)), 1e-9)
    n = np.array([-u[1], u[0]])
    d.polygon([tuple(p1), tuple(p1 - 11 * u + 5 * n), tuple(p1 - 11 * u - 5 * n)], fill=col)


def curve(a, b, bend):
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = (a + b) / 2 + bend * np.array([-(b - a)[1], (b - a)[0]])
    t = np.linspace(0, 1, 60)[:, None]
    return (1 - t) ** 2 * a + 2 * (1 - t) * t * c + t ** 2 * b


def tag(d, lut, k, xy, text, col, bg=(16, 16, 18), fg=None, font=F12):
    x0, y0, x1, y1 = d.textbbox(xy, text, font=font, anchor="mm")
    x0, y0, x1, y1 = x0 - 3, y0 - 2, x1 + 3, y1 + 2
    d.rectangle((x0, y0, x1, y1), fill=bg, outline=col)
    d.text(xy, text, fill=fg or col, font=font, anchor="mm")
    lut[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1] = k
    return [int(x0), int(y0), int(x1), int(y1)]


def graph(m, body=None, goal=None, here=None, now=None, hz=None, limit=40, stubs=3, cols=None, load=frame):
    g = m.graph()
    kf = g["kf"]
    if not kf:
        raise ValueError("the map has no keyframes")
    hz = hz or rate(m, kf)
    a0, b0 = m.params["prior"]
    order = sorted(kf, key=lambda k: (kf[k]["tick"], k))
    first = {}
    for k in order:
        first.setdefault(kf[k]["submap"], k)
    places = [p for p in m.places() if p["scene"] is not None and p["anchor"]["kid"] in kf]
    par = {s: s for s in first} | {p["pid"]: kf[p["anchor"]["kid"]]["submap"] for p in places}
    box = sorted(places, key=lambda p: (float(np.prod(p["extent_scene"])), p["pid"]))
    axes = {}

    def frame_of(sc):
        if sc not in axes:
            try:
                axes[sc] = m.seg(sc).s.R
            except ValueError:
                axes[sc] = None
        return axes[sc]

    def within(sc, xyz, surface):
        for p in box:
            if p["scene"] == sc and frame_of(sc) is not None and p["surface_now"] in (None, surface) and np.all(np.abs(frame_of(sc) @ (np.asarray(xyz, float) - p["xyz"])) <= p["extent_scene"]):
                return p["pid"]
        return None

    def node_at(a):
        if not a or a.get("kid") not in kf:
            return None
        if box:
            r = m.resolve(a)
            n = within(r["scene"], r["xyz"], r["surface"])
            if n:
                return n
        return kf[a["kid"]]["submap"]

    seq = defaultdict(list)
    for k in order:
        seq[kf[k]["body"]].append((kf[k]["tick"], 0, kf[k]["submap"], {"kid": k, "offset": [0.0, 0.0, 0.0]}, None))
    for b, tr in sorted(m.trail.items()):
        for tick, a in tr:
            n = node_at(a)
            if n:
                seq[b].append((int(tick), 1, n, {"kid": a["kid"], "offset": [float(x) for x in a["offset"]]}, None))
    for e in sorted((e for e in m.log.values() if e["kind"] == "relocalised" and e["submap"] in par), key=lambda e: (e["tick"], e["body"])):
        seq[e["body"]].append((e["tick"], 2, e["submap"], None, e["hypotheses"] or []))
    runs = {}
    for b in sorted(seq):
        rs, cur = [], None
        for tick, kind, n, a, hyp in sorted(seq[b], key=lambda r: (r[0], r[1])):
            if kind == 0 and cur is not None and par[cur] == n:
                n = cur
            if rs and rs[-1]["node"] == n:
                r = rs[-1]
                r["last"] = tick
            else:
                r = {"node": n, "first": tick, "last": tick, "entry": None, "exit": None, "ek": -1, "xk": -1, "hyp": None}
                rs.append(r)
            if a is not None:
                if r["entry"] is None or (kind == 1 and r["ek"] == 0):
                    r["entry"], r["ek"] = a, kind
                if kind == 1 or r["xk"] != 1:
                    r["exit"], r["xk"] = a, kind
            r["hyp"] = hyp if kind == 2 else None if kind == 1 else r["hyp"]
            cur = n
        runs[b] = rs
    pruns = {}
    for b, rs in runs.items():
        out = []
        for r in rs:
            if out and out[-1]["node"] == par[r["node"]]:
                out[-1].update(last=r["last"], exit=r["exit"] or out[-1]["exit"], xk=r["xk"] if r["exit"] else out[-1]["xk"], hyp=r["hyp"])
            else:
                out.append(dict(r, node=par[r["node"]]))
        pruns[b] = out
    outs = [e for e in m.outcomes() if e["scene"] is not None]
    deaths = defaultdict(list)
    for e in outs:
        if e["outcome"] == "death" and not e["censored"]:
            deaths["/".join(str(e["id"]).split("/")[:4])].append(e["tick"])
    obs = defaultdict(list)
    for b, rs in runs.items():
        for r0, r1 in zip(rs, rs[1:]):
            k = "reset" if any(r0["first"] <= t <= r1["first"] for t in deaths[b]) else "walk"
            obs[(r0["node"], r1["node"], k)].append({"body": b, "tick": r1["first"], "time": r1["first"] - r0["first"], "exit": r0["exit"], "entry": r1["entry"]})
    fails, tries = defaultdict(int), defaultdict(int)
    for e in sorted((e for e in m.log.values() if e["kind"] == "traversal"), key=lambda e: (e["tick"], e["id"])):
        s, t, gl = node_at(e["start"]), node_at(e["end"]), node_at(e.get("goal"))
        if s is None:
            continue
        tries[s] += 1
        if e["ok"] and t not in (None, s) and not any(e["tick"] <= o["tick"] <= e["tick_end"] for o in obs.get((s, t, "walk"), ())):
            obs[(s, t, "walk")].append({"body": None, "tick": e["tick_end"], "time": e["tick_end"] - e["tick"], "exit": e["start"], "entry": e["end"], "record": e["id"]})
        if gl not in (None, s) and (not e["ok"] or t != gl):
            fails[(s, gl)] += 1
    st = {n: {"attempts": 0, "harm": 0, "exposure": 0.0, "outcomes": defaultdict(int), "open": 0, "own": []} for n in par}
    for n, k in tries.items():
        for x in {n, par[n]}:
            st[x]["attempts"] += k
    for e in outs:
        n = within(e["scene"], e["xyz"], e["surface_now"]) or kf[e["anchor"]["kid"]]["submap"]
        for x in {n, par[n]}:
            s = st[x]
            s["outcomes"][e["outcome"]] += 1
            s["harm"] += e["outcome"] in HARM and not e["censored"]
            s["exposure"] += float(e["exposure"])
            s["attempts"] += e["outcome"] == "attempt"
    for sc in m.scenes():
        try:
            fr = m.frontier(sc)
        except ValueError:
            continue
        for f in fr:
            if f["anchor"]["kid"] not in kf:
                continue
            n = within(sc, f["xyz"], f["surface"]) or kf[f["anchor"]["kid"]]["submap"]
            st[n]["own"].append(f)
            for x in {n, par[n]}:
                st[x]["open"] += 1
    vis = {}
    for n in par:
        rr = [r for rs in (pruns if par[n] == n else runs).values() for r in rs if r["node"] == n]
        vis[n] = {"visits": len(rr), "first": min((r["first"] for r in rr), default=None), "last": max((r["last"] for r in rr), default=None)}
    if now is None:
        now = max([e["tick"] for e in m.log.values()] + [int(t) for tr in m.trail.values() for t, _ in tr])
    bodies = [body] if isinstance(body, str) else list(body or ())
    hy = defaultdict(dict)
    for b in bodies:
        w = (here or {}).get(b)
        if w is None and runs.get(b):
            r = runs[b][-1]
            w = [(h["submap"], max(float(h.get("score", 0.0)), 0.0)) for h in r["hyp"] if h.get("submap") in par] if r["hyp"] else [(r["node"], 1.0)]
        z = sum(x for _, x in w or ())
        for n, x in w or ():
            hy[n][b] = x / z if z > 0 else 1 / len(w)
    if goal is None:
        gs = sorted((e for e in m.log.values() if e["kind"] == "goal"), key=lambda e: (e["tick"], e["id"]))
        goal = gs[-1]["anchor"] if gs else None
    goal = goal.get("anchor", goal) if goal else None
    gnode = node_at(goal)
    ranked = sorted(par, key=lambda n: (n not in hy, n != gnode, -(vis[n]["last"] if vis[n]["last"] is not None else -1), n))
    pt = {p["pid"]: p["tick"] for p in places}
    shown = sorted(ranked[:limit], key=lambda n: (kf[first[par[n]]]["tick"], par[n], n != par[n], pt.get(n, 0), n))
    did = {n: f"N{i + 1}" for i, n in enumerate(shown)}
    pl = {p["pid"]: p for p in places}
    nodes = {}
    for n in shown:
        s, p = st[n], pl.get(n)
        nodes[did[n]] = {"id": did[n], "map": n, "kind": "place" if p else "patch", "name": p["name"] if p else "", "parent": did.get(par[n]) if p else None,
                         "patch": par[n], "kid": p["anchor"]["kid"] if p else first[n], "confidence": p["confidence"] if p else None, "unc": float(g["cu"].get(par[n], 0.0)),
                         "visits": vis[n]["visits"], "first": vis[n]["first"], "last": vis[n]["last"], "since": None if vis[n]["last"] is None else now - vis[n]["last"],
                         "attempts": s["attempts"], "harm": int(s["harm"]), "exposure": s["exposure"], "danger": (s["harm"] + a0) / (s["exposure"] + a0 + b0) if s["exposure"] > 0 else None,
                         "outcomes": dict(s["outcomes"]), "open": s["open"], "stubs": [], "here": hy.get(n, {}), "goal": n == gnode}
    edges, eobs, front, walks = {}, {}, {}, {}
    key = lambda ab: (shown.index(ab[0]), shown.index(ab[1]))
    for a, b in set((a, b) for a, b, k in obs if k == "walk" and obs[(a, b, k)]) | set(fails):
        os_, fl = obs.get((a, b, "walk"), []), fails.get((a, b), 0)
        ok = len(os_)
        p = (ok + a0) / (ok + fl + a0 + b0)
        al, be = ok + a0, fl + b0
        walks[(a, b)] = {"count": ok, "fail": fl, "time": float(np.median([o["time"] for o in os_])) if os_ else None, "p": p,
                         "sd": math.sqrt(al * be / ((al + be) ** 2 * (al + be + 1))), "obs": os_}
    for i, (ab, w) in enumerate(sorted(((ab, w) for ab, w in walks.items() if ab[0] in did and ab[1] in did), key=lambda x: key(x[0]))):
        eid = f"T{i + 1}"
        edges[eid] = {"id": eid, "type": "traversal", "from": did[ab[0]], "to": did[ab[1]], "map": list(ab), "count": w["count"], "fail": w["fail"], "time": w["time"],
                      "p": w["p"], "sd": w["sd"], "style": STYLE["walk"] if w["count"] else STYLE["never"]}
        eobs[eid] = w["obs"]
    rs_ = [((a, b), o) for (a, b, k), o in obs.items() if k == "reset" and o and a in did and b in did]
    for i, (ab, o) in enumerate(sorted(rs_, key=lambda x: key(x[0]))):
        eid = f"R{i + 1}"
        edges[eid] = {"id": eid, "type": "reset", "from": did[ab[0]], "to": did[ab[1]], "map": list(ab), "count": len(o), "style": STYLE["reset"]}
    al_ = [c for c in sorted(g["cons"].values(), key=lambda c: c["id"]) if c["id"] not in g["gone"] and c["submap_a"] in did and c["submap_b"] in did]
    for i, c in enumerate(al_):
        eid, stt = f"A{i + 1}", "verified" if c["id"] in g["used"] else "candidate"
        edges[eid] = {"id": eid, "type": "alignment", "from": did[c["submap_a"]], "to": did[c["submap_b"]], "map": c["id"], "status": stt, "unc": float(c["unc"]),
                      "views": (c.get("evidence") or {}).get("n_views"), "residual": (c.get("evidence") or {}).get("residual"), "style": STYLE[stt]}
    k = 0
    for n in shown:
        for f in sorted(st[n]["own"], key=lambda f: (-f["cells"], f["surface"]))[:stubs]:
            k += 1
            eid = f"F{k}"
            edges[eid] = {"id": eid, "type": "unexplored", "from": did[n], "surface": f["surface"], "cells": f["cells"], "style": STYLE["unexplored"]}
            front[eid] = f
            nodes[did[n]]["stubs"].append(eid)
    ents = {}
    for inst in sorted(set(g["inst"].values()) & set(m.tracks)):
        for w in m.entities(inst):
            if w is None:
                continue
            a = m.tracks[inst][w["eid"]].hist[-1][2]
            ents[f"E{len(ents) + 1}"] = {"id": f"E{len(ents) + 1}", "map": w["eid"], "cls": w["cls"], "node": did.get(node_at(a)), "status": w["status"], "age": w["age"], "last_seen": w["last_seen"]}
    n = len(shown)
    cols = cols or max(1, min(6, math.ceil(math.sqrt(n * 1.6))))
    rows = math.ceil(n / cols)
    CH = TH + 50
    W, H = max(2 * M + cols * TW + (cols - 1) * GX, 900), HEAD + 2 * M + rows * CH + rows * GY + FOOT
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    nl, el = np.full((H, W), -1, np.int32), np.full((H, W), -1, np.int32)
    rect, grid = {}, {}
    for i, x in enumerate(shown):
        r, c = divmod(i, cols)
        c = c if r % 2 == 0 else cols - 1 - c
        x0, y0 = M + c * (TW + GX), HEAD + M + GY // 2 + r * (CH + GY)
        rect[x], grid[x] = (x0, y0, x0 + TW, y0 + CH), (r, c)
        L = nodes[did[x]]
        im.paste(picture(load(kf[L["kid"]].get("frame_ref")), TW, TH), (x0, y0))
        name = f"{did[x]} '{L['name']}' in {L['parent'] or '?'}" if L["kind"] == "place" else f"{did[x]} patch"
        lines = (name, f"{L['visits']} visit{'' if L['visits'] == 1 else 's'}, last {span(L['since'], hz)} ago",
                 f"try {L['attempts']} harm {L['harm']}/{L['exposure']:g} open {L['open']}")
        for j, t in enumerate(lines):
            d.text((x0 + 3, y0 + TH + 3 + 15 * j), t, fill=INK if j == 0 else DIM, font=F12)
        d.rectangle((x0 - 1, y0 - 1, x0 + TW, y0 + CH), outline=PLACE if L["kind"] == "place" else PATCH, width=2)
        if L["goal"]:
            d.rectangle((x0 - 4, y0 - 4, x0 + TW + 3, y0 + CH + 3), outline=GOAL, width=3)
        if L["here"]:
            d.rectangle((x0 - 8, y0 - 8, x0 + TW + 7, y0 + CH + 7), outline=HERE, width=3)
        nl[y0:y0 + CH, x0:x0 + TW] = i
        yy = y0 + 3
        if L["here"]:
            t = "HERE " + " ".join((f"{b.rsplit('/', 1)[-1]} " if len(bodies) > 1 else "") + f"{w:.2f}" for b, w in sorted(L["here"].items()))
            d.rectangle((x0 + 2, yy, x0 + 2 + d.textlength(t, font=F12) + 6, yy + 15), fill=HERE)
            d.text((x0 + 5, yy + 1), t, fill=(0, 0, 0), font=F12)
            yy += 18
        if L["goal"]:
            d.rectangle((x0 + 2, yy, x0 + 42, yy + 15), fill=GOAL)
            d.text((x0 + 5, yy + 1), "GOAL", fill=(0, 0, 0), font=F12)
    eorder = list(edges)
    centre = lambda n: ((rect[n][0] + rect[n][2]) / 2, (rect[n][1] + rect[n][3]) / 2)
    pad = lambda p, r: r[0] - 9 <= p[0] <= r[2] + 9 and r[1] - 9 <= p[1] <= r[3] + 9
    rev = {v: k for k, v in did.items()}
    for j, eid in enumerate(eorder):
        e = edges[eid]
        if e["type"] == "unexplored":
            x = rev[e["from"]]
            x1, y1 = rect[x][2] - 3, rect[x][1] + 3 + 18 * nodes[e["from"]]["stubs"].index(eid)
            e["box"] = tag(d, el, j, (x1 - 18, y1 + 8), eid, OPEN, bg=OPEN, fg=(0, 0, 0))
            continue
        a, b = rev[e["from"]], rev[e["to"]]
        near = abs(grid[a][0] - grid[b][0]) + abs(grid[a][1] - grid[b][1]) <= 1
        if e["type"] == "alignment" and shown.index(a) > shown.index(b):
            a, b = b, a
        dist = max(float(np.hypot(*np.subtract(centre(b), centre(a)))), 1.0)
        off = (0.0 if near else -(TH + 110) / 2) if e["type"] == "alignment" else 0.13 * dist if near else (TH + 110) / 2
        P = curve(centre(a), centre(b), 2 * off / dist)
        P = [p for p in P if not pad(p, rect[a]) and not pad(p, rect[b])]
        if len(P) < 2:
            continue
        if e["type"] == "traversal":
            col = (WALK if not e["fail"] else MIXED) if e["count"] else NEVER
            stroke(d, P, col, 2, None if e["count"] else (7, 5))
            head(d, P, col)
            t = f"{eid} {e['count']}x {span(e['time'], hz)}" + (f" fail {e['fail']}" if e["fail"] else "") if e["count"] else f"{eid} fail {e['fail']}"
        elif e["type"] == "reset":
            col, t = RESET, f"{eid} respawn {e['count']}x"
            stroke(d, P, col, 2, (2, 4))
            head(d, P, col)
        else:
            col = ALIGN if e["status"] == "verified" else GUESS
            stroke(d, P, col, 2, (9, 6) if e["status"] == "verified" else (2, 5))
            t = f"{eid} unc {e['unc']:.2g}" if e["status"] == "verified" else f"{eid} guess"
        mid = P[len(P) // 2]
        e["box"] = tag(d, el, j, (mid[0], mid[1] - 12 * (e["type"] == "alignment")), t, col)
    hs = ", ".join(f"{did[n]} {w:.2f}" for n in shown for w in hy.get(n, {}).values())
    d.text((M, 8), f"ATLAS revision {g['rev']}: {n} nodes" + (f" ({len(par) - n} more not drawn)" if len(par) > n else "") + (f"; HERE {hs}" if hs else "")
           + (f"; GOAL {did[gnode]}" if gnode in did else ""), fill=INK, font=F14)
    y = H - FOOT + 10
    items = [("walked (count, median time, failed tries)", WALK, None, True), ("walked, some tries failed", MIXED, None, True), ("tried, never made", NEVER, (7, 5), True),
             ("respawn after a death, not a way", RESET, (2, 4), True), ("aligned: same spot seen twice, not a way", ALIGN, (9, 6), False), ("unconfirmed alignment", GUESS, (2, 5), False)]
    for j, (t, col, dash, arrow) in enumerate(items):
        x = M + (j % 3) * 290
        yy = y + (j // 3) * 22
        stroke(d, [(x, yy + 7), (x + 34, yy + 7)], col, 2, dash)
        if arrow:
            head(d, [(x, yy + 7), (x + 34, yy + 7)], col)
        d.text((x + 42, yy), t, fill=DIM, font=F12)
    view = {"id": f"{m.arm}/atlas/{g['rev']}", "revision": g["rev"], "rgb": np.asarray(im), "lookup": nl, "elookup": el, "order": [did[x] for x in shown], "eorder": eorder,
            "legend": {"nodes": nodes, "edges": edges, "entities": ents, "hidden": len(par) - n, "here": {b: {did.get(x, x): w[b] for x, w in hy.items() if b in w} for b in bodies},
                       "goal": did.get(gnode), "now": now, "hz": hz},
            "panels": {}, "bodies": bodies, "_runs": {"node": runs, "patch": pruns}, "_obs": eobs, "_walks": walks, "_front": front, "_goal": goal, "_at": node_at, "_did": did, "_hy": hy}
    for x in shown:
        nodes[did[x]]["box"] = list(rect[x])
    return view


def under(view, px):
    x, y = int(px[0]), int(px[1])
    if not (0 <= y < view["lookup"].shape[0] and 0 <= x < view["lookup"].shape[1]):
        return None
    j = int(view["elookup"][y, x])
    if j >= 0:
        return view["eorder"][j]
    i = int(view["lookup"][y, x])
    return view["order"][i] if i >= 0 else None


def brief(view):
    L, hz = view["legend"], view["legend"]["hz"]
    out = [f"ATLAS revision {view['revision']}: {len(L['nodes'])} nodes" + (f", {L['hidden']} more not drawn" if L["hidden"] else "")]
    for i in view["order"]:
        n = L["nodes"][i]
        name = f"place '{n['name']}' in {n['parent'] or 'an undrawn patch'}" if n["kind"] == "place" else "patch"
        bits = [f"{n['visits']} visit{'' if n['visits'] == 1 else 's'}" + (f", last {span(n['since'], hz)} ago" if n["since"] is not None else ""),
                f"tries {n['attempts']}", f"harm {n['harm']} in exposure {n['exposure']:g}"] + [f"{k} {v}" for k, v in sorted(n["outcomes"].items()) if k not in HARM and k != "attempt"]
        bits.append(f"{n['open']} unexplored connections" + (f" ({', '.join(n['stubs'])} drawn)" if n["stubs"] else ""))
        if n["here"]:
            bits.append("HERE " + " ".join(f"{b.rsplit('/', 1)[-1]} {w:.2f}" for b, w in sorted(n["here"].items())))
        out.append(f"{i} {name}: " + "; ".join(bits) + ("; GOAL" if n["goal"] else ""))
    for e in L["edges"].values():
        if e["type"] == "traversal":
            out.append(f"{e['id']} {e['from']} -> {e['to']}: " + (f"walked {e['count']}x, median {span(e['time'], hz)}" if e["count"] else "tried, never made")
                       + (f", {e['fail']} failed tries" if e["fail"] else "") + f" (success {e['p']:.2f} +- {e['sd']:.2f})")
        elif e["type"] == "reset":
            out.append(f"{e['id']} {e['from']} -> {e['to']}: respawn after a death {e['count']}x, not a way")
        elif e["type"] == "alignment":
            out.append(f"{e['id']} {e['from']} ~ {e['to']}: " + ("verified alignment, probably the same spot" if e["status"] == "verified" else "unconfirmed alignment guess")
                       + f" (unc {e['unc']:.2g}" + (f", {e['views']} views" if e["views"] else "") + "), not a way to walk")
        else:
            out.append(f"{e['id']} unexplored connection out of {e['from']} ({e['cells']} cells of edge)")
    for e in L["entities"].values():
        out.append(f"{e['id']} tracked {e['cls']} in {e['node'] or 'an undrawn node'} ({e['status']})")
    return "\n".join(out)


def panel(m, view, node, body=None, layers=None, size=384, load=frame):
    n = view["legend"]["nodes"][node]
    g = m.graph()
    sc = g["scene"][n["patch"]]
    s = m.seg(sc).s
    mine = np.isin(s.best, [i for i, k in enumerate(s.kids) if g["kf"][k]["submap"] == n["patch"]])
    v = s.vox[mine] if mine.any() else s.vox
    vx0, vx1, vy0, vy1 = int(v[:, 0].min()), int(v[:, 0].max()), int(v[:, 1].min()), int(v[:, 1].max())
    nx, ny = int(np.ptp(s.vox[:, 0])) + 1, int(np.ptp(s.vox[:, 1])) + 1
    c = min(max(1, size // max(vx1 - vx0 + 1, vy1 - vy0 + 1)), max(1, 4096 // max(nx, ny)))
    snap = m.render(sc, body=body, layers=layers, size=c * max(nx, ny))
    x0, y1, c = snap["origin"][0], snap["origin"][1], snap["cell_px"]
    k0, k1, r0, r1 = (vx0 - x0) * c, (vx1 - x0 + 1) * c, (y1 - vy1) * c, (y1 - vy0 + 1) * c
    crop = dict(snap, origin=[vx0, vy1], **{f: snap[f][r0:r1, k0:k1] for f in ("rgb", "elev", "depth", "surface", "explored", "danger", "unc")})
    R, vs = np.asarray(snap["R"]), snap["voxel"]
    at = lambda xyz: ((float(R[0] @ xyz) / vs - vx0) * c, (vy1 + 1 - float(R[1] @ xyz) / vs) * c)
    top = crop["rgb"].astype(np.float64)
    dg = np.nan_to_num(crop["danger"])
    top = np.where((dg > 0)[..., None], top * (1 - 0.6 * dg[..., None]) + np.array([255.0, 0, 0]) * 0.6 * dg[..., None], top)
    tim = Image.fromarray(top.astype(np.uint8))
    d = ImageDraw.Draw(tim)
    did = view["_did"]
    for p in snap["places"]:
        if p["pid"] in did:
            (u, w), e = at(np.asarray(p["xyz"])), np.asarray(p["extent_scene"]) / vs * c
            d.rectangle((u - e[0], w - e[1], u + e[0], w + e[1]), outline=PLACE, width=2)
            d.text((u, w - e[1] - 8), did[p["pid"]], fill=PLACE, font=F12, anchor="mm")
    for fid, f in view["_front"].items():
        if view["legend"]["edges"][fid]["from"] == node:
            d.text(at(np.asarray(f["xyz"])), fid, fill=OPEN, font=F12, anchor="mm")
    eids = {e["map"]: k for k, e in view["legend"]["entities"].items()}
    for w in snap["entities"]:
        u, y = at(np.asarray(w["xyz"]))
        d.rectangle((u - 4, y - 4, u + 4, y + 4), outline=ALIGN, width=2)
        d.text((u + 6, y - 6), eids.get(w["eid"], "E?"), fill=ALIGN, font=F12)
    if snap["self"] is not None:
        u, y = at(np.asarray(snap["self"]["xyz"]))
        d.ellipse((u - 5, y - 5, u + 5, y + 5), outline=HERE, width=3)
    r = m.resolve(view["_goal"]) if view["_goal"] else None
    if r is not None and r["scene"] == sc:
        u, y = at(np.asarray(r["xyz"]))
        d.line((u - 7, y - 7, u + 7, y + 7), fill=GOAL, width=3)
        d.line((u - 7, y + 7, u + 7, y - 7), fill=GOAL, width=3)
    e = g["kf"][n["kid"]]
    hw = e["hw"]
    hh = max(tim.height, 240)
    pic = picture(load(e.get("frame_ref")), int(round(hh * hw[1] / hw[0])), hh)
    pid = f"P{len(view['panels']) + 1}"
    T = 26
    im = Image.new("RGB", (tim.width + 8 + pic.width, T + hh), BG)
    im.paste(tim, (0, T))
    im.paste(pic, (tim.width + 8, T))
    dd = ImageDraw.Draw(im)
    dd.text((4, 6), f"{pid}: {node} {n['name'] or n['kind']} - top-down of the patch (left), a view a body saw there (right)", fill=INK, font=F14)
    p = {"id": pid, "node": node, "kid": n["kid"], "snap": crop, "map": [0, T, tim.width, tim.height], "view": [tim.width + 8, T, pic.width, pic.height], "grid": list(hw),
         "rgb": np.asarray(im), "layers": snap["layers"]}
    view["panels"][pid] = p
    return p


def pick(m, p, px, surface=None):
    x, y = float(px[0]), float(px[1])
    mx, my, mw, mh = p["map"]
    if mx <= x < mx + mw and my <= y < my + mh:
        r = m.click(p["snap"], (int(x - mx), int(y - my)), surface)
        return r["anchor"], r["surface"], {"stale": r["stale"], "source": "top-down click"}
    vx, vy, vw, vh = p["view"]
    if vx <= x < vx + vw and vy <= y < vy + vh:
        e = m.graph()["kf"][p["kid"]]
        o = m.obs[e["key"]]
        H, W = p["grid"]
        dist = np.abs(o["px"].astype(np.float64) - [(x - vx) * W / vw, (y - vy) * H / vh]).max(1) if len(o["px"]) else np.zeros(0)
        if not len(dist) or dist.min() > m.params["stride"]:
            raise Pick("no 3-D point under that pixel of the view (sky, the body itself or a moving thing)")
        a = {"kid": p["kid"], "offset": [float(v) for v in o["p"][int(np.argmin(dist))]]}
        r = m.resolve(a)
        return a, r["surface"] if r else None, {"stale": False, "source": "view click"}
    raise Pick("outside the panel's pictures")


def route(view, a, b):
    did, rev = view["_did"], {v: k for k, v in view["_did"].items()}
    a, b = rev.get(a, a), rev.get(b, b)
    if a == b:
        return {"nodes": [did.get(a, a)], "hops": [], "time": 0.0, "status": "already there"}
    adj = defaultdict(list)
    for (x, y), w in sorted(view["_walks"].items()):
        if w["count"]:
            adj[x].append((w["time"] / w["p"], y, w))
    best, heap, prev = {a: 0.0}, [(0.0, a)], {}
    while heap:
        c, x = heapq.heappop(heap)
        if x == b:
            break
        if c > best[x]:
            continue
        for dc, y, w in adj[x]:
            if c + dc < best.get(y, math.inf):
                best[y], prev[y] = c + dc, (x, w)
                heapq.heappush(heap, (c + dc, y))
    if b not in prev:
        return {"nodes": [], "hops": [], "time": None, "status": "no observed route; explore or pick another goal"}
    hops, y = [], b
    while y != a:
        x, w = prev[y]
        o = max(w["obs"], key=lambda o: o["tick"])
        hops.append({"from": did.get(x, x), "to": did.get(y, y), "exit": o["exit"], "entry": o["entry"], "time": w["time"], "p": w["p"]})
        y = x
    hops = hops[::-1]
    return {"nodes": [hops[0]["from"]] + [h["to"] for h in hops], "hops": hops, "time": float(sum(h["time"] for h in hops)), "status": "observed route"}


def anchored(m, kind, a, node, surface, **kw):
    g = m.graph()
    off = [float(x) for x in a["offset"]]
    return {"kind": kind, "node": node, "patch": g["kf"][a["kid"]]["submap"], "keyframe": a["kid"], "offset": off, "anchor": {"kid": a["kid"], "offset": off},
            "surface": surface, "entity": None, "relation": None, "revision": g["rev"]} | kw


def goal(m, view, a, body=None):
    kind, ref, L, did = a.get("kind"), a.get("id"), view["legend"], view["_did"]
    try:
        if kind == "place":
            n = L["nodes"][ref]
            if n["kind"] == "place":
                anc = m.log[f"place:{n['map']}"]["anchor"]
                out = anchored(m, kind, anc, ref, m.resolve(anc)["surface"], source="named place")
            else:
                rr = [(r["first"], b == body, r) for b, rs in view["_runs"]["patch"].items() for r in rs if r["node"] == n["map"] and r["entry"]]
                if not rr:
                    return {"kind": kind, "id": ref, "error": "no visit with a known entry", "revision": m.rev}
                r = max(rr, key=lambda x: (x[1], x[0]))[2]
                feet = r["ek"] == 1
                out = anchored(m, kind, r["entry"], ref, m.resolve(r["entry"])["surface"] if feet else None, source="entry of the latest visit (" + ("feet" if feet else "camera view") + ")")
        elif kind == "click":
            p = view["panels"][ref]
            px = a.get("px") or [a["rel"][0] * p["rgb"].shape[1] / 1000, a["rel"][1] * p["rgb"].shape[0] / 1000]
            anc, surf, extra = pick(m, p, px, a.get("surface"))
            out = anchored(m, kind, anc, did.get(view["_at"](anc)), surf, panel=ref, **extra)
        elif kind in ("entity", "relation"):
            eid = L["entities"].get(ref, {}).get("map", ref)
            inst = next((i for i, d in m.tracks.items() if eid in d), None)
            if inst is None:
                return {"kind": kind, "id": ref, "error": "unknown entity", "revision": m.rev}
            if kind == "relation" and a.get("relation") not in RELATIONS:
                return {"kind": kind, "id": ref, "error": f"relation must be one of {', '.join(RELATIONS)}", "revision": m.rev}
            h = m.tracks[inst][eid].hist[-1][2]
            anc, w = {"kid": h["kid"], "offset": h["offset"]}, m.entity(eid)
            r = m.resolve(anc)
            out = anchored(m, kind, anc, did.get(view["_at"](anc)), r["surface"] if r else None, entity=eid, relation=a.get("relation") if kind == "relation" else None,
                           status=w["status"], age=w["age"], source="tracked thing")
        elif kind == "frontier":
            f, e = view["_front"][ref], L["edges"][ref]
            out = anchored(m, kind, f["anchor"], e["from"], f["surface"], edge=ref, cells=f["cells"], source="unexplored connection")
        else:
            return {"kind": kind, "id": ref, "error": f"kind must be one of {', '.join(KINDS)}", "revision": m.rev}
    except Pick as e:
        lo = min((s["elev"] for s in e.surfaces), default=0.0)
        return {"kind": kind, "id": ref, "error": e.reason, "surfaces": [{"surface": s["surface"], "layer": i, "height": float(s["elev"] - lo)} for i, s in
                                                                      enumerate(sorted(e.surfaces, key=lambda s: -s["elev"]))], "revision": m.rev}
    except (KeyError, TypeError, IndexError):
        return {"kind": kind, "id": ref, "error": f"unknown id {ref}", "revision": m.rev}
    hy = view["_hy"]
    src = max(((w, n) for n, d in hy.items() for b, w in d.items() if b == body), default=None)
    if src is not None and out["node"] is not None:
        out["route"] = route(view, src[1], out["node"])
    return out


def approach(m, view, node, n=4, body=None, k=3, load=frame):
    L = view["legend"]["nodes"][node]
    g = m.graph()
    ticks = defaultdict(list)
    for kid, e in sorted(g["kf"].items(), key=lambda x: (x[1]["tick"], x[0])):
        ticks[e["body"]].append((e["tick"], kid))
    rows = []
    for b, rs in view["_runs"]["node" if L["kind"] == "place" else "patch"].items():
        if body is not None and b != body:
            continue
        for r in rs:
            if r["node"] == L["map"]:
                ks = [(t, kid) for t, kid in ticks[b] if t < r["first"]][-n:]
                rows.append({"body": b, "arrival": r["first"], "kids": [kid for _, kid in ks], "before": [r["first"] - t for t, _ in ks]})
    rows = sorted(rows, key=lambda r: (r["arrival"], r["body"]))[-k:]
    rows = [r for r in rows if r["kids"]]
    if not rows:
        return {"node": node, "rows": [], "rgb": None}
    w, h, T = TW, TH, 22
    im = Image.new("RGB", (n * (w + 6) + 6, len(rows) * (h + T + 6) + 6), BG)
    d = ImageDraw.Draw(im)
    hz = view["legend"]["hz"]
    for i, r in enumerate(rows):
        y = 6 + i * (h + T + 6)
        d.text((6, y + 2), f"{node}: {r['body'].rsplit('/', 1)[-1]} arriving at {span(r['arrival'], hz)} since power-on", fill=INK, font=F12)
        for j, (kid, dt) in enumerate(zip(r["kids"], r["before"])):
            x = 6 + j * (w + 6)
            im.paste(picture(load(g["kf"][kid].get("frame_ref")), w, h), (x, y + T))
            d.text((x + 3, y + T + 3), f"-{span(dt, hz)}", fill=OPEN, font=F12)
    return {"node": node, "rows": rows, "rgb": np.asarray(im)}


class Atlas:
    def __init__(self, m, bodies, load=frame, frames=4, size=384, live=True):
        self.m, self.bodies, self.load, self.frames, self.size, self.live = m, list(bodies), load, frames, size, live
        self.views, self.ready, self.busy, self.worker = {}, {}, threading.Lock(), None

    def render(self, i):
        b = self.bodies[i]
        try:
            v = graph(self.m, body=b, load=self.load)
        except ValueError:
            return
        here = max(((w, n) for n, d in v["_hy"].items() for bb, w in d.items() if bb == b), default=(0, None))[1]
        pics, nodes = [v["rgb"]], [x for x in dict.fromkeys((v["_did"].get(here), v["legend"]["goal"])) if x]
        for n in nodes:
            try:
                pics.append(panel(self.m, v, n, body=b, size=self.size, load=self.load)["rgb"])
            except ValueError:
                pass
        if nodes:
            ap = approach(self.m, v, nodes[-1], n=self.frames, body=b, load=self.load)
            if ap["rgb"] is not None:
                pics.append(ap["rgb"])
        self.ready[i] = (v, pics, f"\n\n{PLAY}\n{brief(v)}\nPanels shown: {', '.join(v['panels']) or 'none'}.")

    def show(self, i, t):
        if self.busy.acquire(blocking=not self.live):
            def run():
                try:
                    self.render(i)
                finally:
                    self.busy.release()
            if self.live:
                self.worker = threading.Thread(target=run, daemon=True)
                self.worker.start()
            else:
                run()
        r = self.ready.get(i)
        if r is None:
            return [], ""
        self.views[i] = r[0]
        return r[1], r[2]

    def goal(self, i, a):
        v = self.views.get(i)
        return {"kind": a.get("kind"), "error": "no atlas was shown with that decision"} if v is None else goal(self.m, v, a, body=self.bodies[i])
