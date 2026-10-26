import argparse
import json
from pathlib import Path

import numpy as np

from landings import telemetry, wall

HZ, STAGES = 10.0, {1: "door", 2: "castle", 3: "painting room", 4: "BoB", 5: "lawn"}


def stage(level, pos):
    level, x, z = np.asarray(level), pos[..., 0], pos[..., 2]
    s = np.zeros(level.shape, int)
    s = np.where((level == 16) & (np.hypot(x, z + 3155) < 1200), 1, s)
    s = np.where(level == 6, np.where((np.hypot(x + 3122, z + 793) < 1500) | (x < -3000), 3, 2), s)
    return np.where(level == 9, np.where(np.hypot(x - 260, z - 1920) < 600, 5, 4), s)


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


def score(runs, hours=None, B=2000, seed=0):
    L, bh, nr = [], 0.0, 0
    for run in runs:
        D = telemetry(run)
        T, m = D["level"].shape
        rs = resets(run, m)
        L += [lives(D["level"][:, i], D["pos"][:, i], D["health"][:, i], D["action"][:, i], rs[i]) for i in range(m)]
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
    warp = [x for b in L for j, x in enumerate(b) if x["deepest"] >= 2 and x["kind"] == "respawn" and j > 0 and b[j - 1]["death_level"] == 16]
    out["castle_lives_after_a_grounds_death"] = len(warp)
    return out, L


def main():
    p = argparse.ArgumentParser(description="Q2's ladder (evaluation only, never read by the agent): drive.py's Route stages per body and per life")
    p.add_argument("runs", nargs="+")
    p.add_argument("--hours", help="'wall' for body-hours from the run's log.jsonl (real-time fleet); default bodies x ticks / 36000")
    p.add_argument("--out")
    a = p.parse_args()
    rows = [score([r], a.hours)[0] for r in a.runs] + ([score(a.runs, a.hours)[0]] if len(a.runs) > 1 else [])
    for S in rows:
        print(json.dumps(S))
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
