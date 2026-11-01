import argparse
import json
from pathlib import Path

import numpy as np

from landings import telemetry, wall

HZ, STAGES, JUMP_IN = 10.0, {1: "door", 2: "castle", 3: "painting room", 4: "BoB", 5: "lawn"}, 30
ENTRY, RINGS, VISIT, BAND = (-6525.0, 6431.0), (2000.0, 5000.0), 600, (0.5, 0.4)
SUMMIT, POST, LAND, HIGH, NEAR = (3702.0, 4193.0, -3956.0), (260.0, 1920.0), 50.0, 1600.0, 5000.0
ZONES = ("grounds", "door", "castle", "painting room", "BoB", "BoB 2 km", "BoB 5 km", "lawn")


def stage(level, pos, room=None):
    level, x, z = np.asarray(level), pos[..., 0], pos[..., 2]
    s = np.zeros(level.shape, int)
    s = np.where((level == 16) & (np.hypot(x, z + 3155) < 1200), 1, s)
    s = np.where(level == 6, np.where((x < room) if room is not None else ((np.hypot(x + 3122, z + 793) < 1500) | (x < -3000)), 3, 2), s)
    return np.where(level == 9, np.where(np.hypot(x - 260, z - 1920) < 600, 5, 4), s)


def zone(level, pos, act, room=None):
    level, s, x, z = np.asarray(level), stage(level, pos, room), pos[..., 0], pos[..., 2]
    r = np.hypot(x - ENTRY[0], z - ENTRY[1])
    out = np.where(s == 4, np.where(r < RINGS[0], 4, np.where(r < RINGS[1], 5, 6)), np.where(s == 5, 7, np.where(s > 0, s, np.where(level == 16, 0, -1))))
    return np.where((np.asarray(act) != 0) & (np.abs(pos).sum(-1) > 0), out, -1)


def visits(Z, deaths, k, cap=VISIT):
    out, start, dead = [], None, set(int(d) for d in deaths)
    for t, z in enumerate(Z):
        if start is not None:
            why = "death" if t in dead else "pass" if z > k else "left" if 0 <= z < k or (z >= 0 and z != k) else "timeout" if t - start >= cap else None
            if why:
                out.append((start, t, why))
                start = t if why == "timeout" else None
        if start is None and z == k and t not in dead:
            start = t
    if start is not None:
        out.append((start, len(Z), "censored"))
    return out


def q3(runs, hours=None, room=None):
    B, bh = [], 0.0
    for run in runs:
        D = telemetry(run)
        T, m = D["level"].shape
        rs = resets(run, m)
        for i in range(m):
            Z = zone(D["level"][:, i], D["pos"][:, i], D["action"][:, i], room)
            hp, act = D["health"][:, i].astype(int), D["action"][:, i].astype(np.int64)
            deaths = list(np.flatnonzero((hp[:-1] >= 0x100) & (hp[1:] < 0x100) & (act[1:] != 0)) + 1)
            B.append({"run": str(run), "body": i, "Z": Z, "deaths": deaths, "restarts": rs[i], "T": T, "visits": {k: visits(Z, deaths, k) for k in range(len(ZONES) - 1)}})
        bh += wall(run, T, m) if hours == "wall" else m * T / HZ / 3600
    n, out = len(B), {"runs": [str(r) for r in runs], "bodies": len(B), "body_hours": round(bh, 3), "zones": {}, "transitions": {}}
    for k, name in enumerate(ZONES):
        first = [int(np.argmax(b["Z"] >= k)) for b in B if (b["Z"] >= k).any()]
        out["zones"][name] = {"reads": len(first), "share": round(len(first) / n, 4), "seconds_to_first": [round(float(q) / HZ, 1) for q in np.percentile(first, [10, 50, 90])] if first else None}
    obstacle = None
    for k in range(len(ZONES) - 1):
        V = [v for b in B for v in b["visits"][k]]
        reach = [b for b in B if (b["Z"] == k).any()]
        passed = [b for b in reach if any(w == "pass" for _, _, w in b["visits"][k])]
        alive = sum(e - s for s, e, w in V) / HZ
        back = [(b2[0] - a[1]) / HZ for b in B for a, b2 in zip(b["visits"][k], b["visits"][k][1:]) if a[2] != "pass"]
        row = {"from": ZONES[k], "to": ZONES[k + 1], "reads_reach": len(reach), "reads_pass": len(passed), "pass_share": round(len(passed) / max(len(reach), 1), 4), "visits": len(V),
               "passes": sum(w == "pass" for *_, w in V), "deaths": sum(w == "death" for *_, w in V), "timeouts": sum(w == "timeout" for *_, w in V), "left": sum(w == "left" for *_, w in V),
               "censored": sum(w == "censored" for *_, w in V), "seconds_in_zone": round(alive, 1), "visits_per_body_hour": round(len(V) / max(bh, 1e-9), 2),
               "passes_per_visit": round(sum(w == "pass" for *_, w in V) / max(len(V), 1), 4), "seconds_back_median": round(float(np.median(back)), 1) if back else None}
        out["transitions"][f"{k}"] = row
        if obstacle is None and len(reach) >= BAND[0] * n and len(passed) <= BAND[1] * len(reach):
            obstacle = k
    out["obstacle"] = None if obstacle is None else {"transition": obstacle, "from": ZONES[obstacle], "to": ZONES[obstacle + 1]}
    if obstacle is None:
        deep = max([k for k, name in enumerate(ZONES) if out["zones"][name]["share"] > BAND[1]], default=0)
        if deep + 1 < len(ZONES):
            gaps = [((np.argmax(b["Z"] >= deep + 1) - np.argmax(b["Z"] >= deep)) / HZ if (b["Z"] >= deep + 1).any() else 2400.0) for b in B if (b["Z"] >= deep).any()]
            out["fallback"] = {"deepest_over_band": ZONES[deep], "next": ZONES[deep + 1], "seconds_to_next": [round(float(q), 1) for q in np.percentile(gaps, [10, 50, 90])] if gaps else None}
    return out, B


def resets(run, n):
    out, p = [[] for _ in range(n)], Path(run) / "events.jsonl"
    if p.exists():
        for r in map(json.loads, (x for x in open(p) if x.strip())):
            if r.get("kind") == "reset" and r["tick"] > 5:
                out[r["env"]].append(r["tick"])
    return out


def lives(level, pos, hp, act, restarts=()):
    hp, act, s = np.asarray(hp, int), np.asarray(act, np.int64), stage(level, pos)
    T = len(act)
    deaths = list(np.flatnonzero((hp[:-1] >= 0x100) & (hp[1:] < 0x100) & (act[1:] != 0)) + 1)
    cuts = sorted({(t, "death") for t in deaths} | {(int(t), "restart") for t in restarts if 0 < t < T})
    out, start, kind = [], 0, "power-on"
    for t, why in cuts + [(T, "censored")]:
        if t <= start:
            continue
        seg, v = s[start:t], act[start:t] != 0
        first = {k: int(np.argmax((seg >= k) & v)) for k in STAGES if (seg[v] >= k).any()}
        out.append({"start": start, "end": t, "kind": kind, "why": why, "deepest": int(seg[v].max()) if v.any() else 0, "first": first,
                    "death_level": int(level[t - 1]) if why == "death" else None})
        start, kind = t, "respawn" if why == "death" else "power-on"
    return out


def painting(D, i, mesh):
    from landings import jumps
    lv, pos = D["level"][:, i], D["pos"][:, i]
    s = stage(lv, pos)
    out = []
    for r in jumps(lv, pos, D["action"][:, i], D["health"][:, i], {6: mesh}, i):
        if s[r["tick"] - 1] == 3:
            hit = np.flatnonzero(lv[r["tick"]:r["tick"] + JUMP_IN] == 9)
            out.append({"tick": r["tick"], "bob": bool(len(hit)), "lag": int(hit[0]) if len(hit) else None, "censored": r["tick"] + JUMP_IN > len(lv)})
    return out


def bob(D, cell=500.0):
    out = []
    for i in range(D["level"].shape[1]):
        pos, act, hp = D["pos"][:, i], D["action"][:, i].astype(np.int64), D["health"][:, i].astype(int)
        on = (D["level"][:, i] == 9) & (act != 0) & (np.abs(pos).sum(-1) > 0)
        if not on.any():
            out.append(None)
            continue
        p = pos[on]
        far = np.hypot(p[:, 0] - ENTRY[0], p[:, 2] - ENTRY[1])
        cells = len({(int(a // cell), int(b // cell)) for a, b in zip(p[:, 0], p[:, 2])})
        dead = np.flatnonzero((hp[:-1] >= 0x100) & (hp[1:] < 0x100) & (act[1:] != 0)) + 1
        pre = np.flatnonzero(on[:dead[0] if len(dead) else len(on)])
        land = pre[pos[pre, 1] <= LAND]
        q = pos[pre[pre >= land[0]]] if len(land) else None
        ds = None if q is None else np.linalg.norm(q - np.array(SUMMIT), axis=1)
        out.append({"seconds": round(float(on.sum()) / HZ, 1), "far": float(far.max()), "cells": cells, "high": None if q is None else float(q[:, 1].max()),
                    "mount": None if q is None else float(q[ds < NEAR, 1].max()) if (ds < NEAR).any() else 0.0, "summit": None if q is None else float(ds.min()),
                    "post": None if q is None else float(np.hypot(q[:, 0] - POST[0], q[:, 2] - POST[1]).min())})
    return out


def bob_summary(rows):
    r = [x for x in rows if x is not None]
    if not r:
        return {"bodies_in": 0}
    far, cells = (np.array([x[k] for x in r]) for k in ("far", "cells"))
    high, mount, summit, post = (np.array([x[k] for x in r if x["high"] is not None]) for k in ("high", "mount", "summit", "post"))
    q = lambda v, f: round(float(f(v))) if len(v) else None
    return {"bodies_in": len(r), "seconds_median": round(float(np.median([x["seconds"] for x in r])), 1), "far_median": round(float(np.median(far))), "far_max": round(float(far.max())),
            "bodies_far_2000": int((far >= 2000).sum()), "bodies_far_5000": int((far >= 5000).sum()), "cells_median": float(np.median(cells)), "cells_max": int(cells.max()),
            "cells_total": int(cells.sum()), "bodies_landed": len(high), "high_median": q(high, np.median), "high_max": q(high, np.max), "bodies_high_1600": int((high >= HIGH).sum()), "bodies_mount_1600": int((mount >= HIGH).sum()), "mount_max": q(mount, np.max),
            "summit_median": q(summit, np.median), "summit_min": q(summit, np.min), "bodies_summit_5000": int((summit < 5000).sum()), "post_min": q(post, np.min),
            "bodies_post_300": int((post < 300).sum()), "bodies_post_1000": int((post < 1000).sum())}


def score(runs, hours=None, B=2000, seed=0):
    from landings import Mesh
    L, bh, nr, J, mesh, BB = [], 0.0, 0, [], Mesh.level(6), []
    for run in runs:
        D = telemetry(run)
        T, m = D["level"].shape
        BB += bob(D)
        rs = resets(run, m)
        L += [[dict(x, run=str(run), body=i) for x in lives(D["level"][:, i], D["pos"][:, i], D["health"][:, i], D["action"][:, i], rs[i])] for i in range(m)]
        J += [[j for j in painting(D, i, mesh) if not j["censored"]] for i in range(m)]
        bh, nr = bh + (wall(run, T, m) if hours == "wall" else m * T / HZ / 3600), nr + sum(len(r) for r in rs)
    n = len(L)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, n, (B, n))
    out = {"runs": [str(r) for r in runs], "bodies": n, "body_hours": round(bh, 3),
           "restarts": nr, "deaths": sum(x["why"] == "death" for b in L for x in b),
           "deaths_by_level": {str(k): sum(x["death_level"] == k for b in L for x in b) for k in (6, 9, 16, 26)}, "stages": {}}
    for k, name in STAGES.items():
        anyb = np.array([any(x["deepest"] >= k for x in b) for b in L])
        before = np.array([b[0]["deepest"] >= k for b in L])
        per = [(i, x) for i, b in enumerate(L) for x in b]
        hit = np.array([x["deepest"] >= k for _, x in per], float)
        body = np.array([i for i, _ in per])
        tot, cnt = np.bincount(body, hit, n), np.bincount(body, minlength=n).astype(float)
        p = hit.mean() if len(hit) else 0.0
        bs = tot[ix].sum(1) / np.maximum(cnt[ix].sum(1), 1)
        de = float(bs.var() / (p * (1 - p) / len(hit))) if 0 < p < 1 else None
        times = [x["first"][k] / HZ for _, x in per if k in x["first"]]
        gaps = [(x["first"][k] - x["first"][2]) / HZ for _, x in per if k in x["first"] and x["first"].get(2, 0) > 0 and k > 2]
        out["stages"][name] = {"bodies_any": int(anyb.sum()), "bodies_before_first_death": int(before.sum()),
                               "lives": {c: [int(sum(x["deepest"] >= k for _, x in per if x["kind"] == c)), int(sum(x["kind"] == c for _, x in per))] for c in ("power-on", "respawn")},
                               "per_life": round(float(p), 4), "design_effect": None if de is None else round(de, 2),
                               "seconds_into_life_median": round(float(np.median(times)), 1) if times else None,
                               "seconds_after_castle": [round(float(q), 1) for q in np.percentile(gaps, [0, 50, 100])] if gaps else None}
    pj = [j for b in J for j in b]
    out["painting_jumps"] = {"attempts": len(pj), "per_body_hour": round(len(pj) / bh, 2) if bh else None, "bodies": sum(bool(b) for b in J),
                             "bob_within_3_s": sum(j["bob"] for j in pj), "per_attempt": round(sum(j["bob"] for j in pj) / len(pj), 4) if pj else None,
                             "lag_ticks": sorted(j["lag"] for j in pj if j["bob"])}
    warp = [x for b in L for j, x in enumerate(b) if x["deepest"] >= 2 and x["kind"] == "respawn" and j > 0 and b[j - 1]["death_level"] == 16]
    out["castle_lives_after_a_grounds_death"] = len(warp)
    out["bob"] = bob_summary(BB)
    return out, L


def sheet(L, path, k=12, seed=0):
    from senses import film
    rows = []
    for x in (x for b in L for x in b if x["end"] - x["start"] > 40):
        d = x["deepest"]
        at = x["start"] + x["first"].get(d, (x["end"] - x["start"]) // 2)
        rows.append((x["run"], x["body"], (x["start"] + 10, at, (x["start"] + x["end"]) // 2, x["end"] - 10),
                     f"{x['kind']} life {x['start']}-{x['end']} ends {x['why']}; deepest {STAGES.get(d, 'grounds')} at {at}" + (f"; died in level {x['death_level']}" if x["death_level"] else "")))
    film(rows, path, k, seed)


def main():
    p = argparse.ArgumentParser(description="Q2's ladder (evaluation only, never read by the agent): drive.py's Route stages per body and per life")
    p.add_argument("runs", nargs="+")
    p.add_argument("--hours", help="'wall' for body-hours from the run's log.jsonl (real-time fleet); default bodies x ticks / 36000")
    p.add_argument("--out")
    p.add_argument("--sheet", help="a contact sheet of 12 random lives (start, deepest stage, middle, end)")
    p.add_argument("--q3", help="also write Q3's zones, visits per transition and the obstacle by the band rule to this file")
    p.add_argument("--room", type=float, default=None, help="the painting room as level 6 with x below this (declared for the D025 run: -3300, from R062's sheet); default the old circle-or-x<-3000 rule")
    a = p.parse_args()
    if a.q3:
        Path(a.q3).write_text(json.dumps(q3(a.runs, a.hours, a.room)[0], indent=1))
    rows = [score([r], a.hours)[0] for r in a.runs] + ([score(a.runs, a.hours)[0]] if len(a.runs) > 1 else [])
    for S in rows:
        print(json.dumps(S))
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))
    if a.sheet:
        sheet(score(a.runs, a.hours)[1], a.sheet)


if __name__ == "__main__":
    main()
