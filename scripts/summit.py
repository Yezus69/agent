import glob
import json
import sys
from pathlib import Path

import numpy as np

KING = np.array([1636.0, 4242.0, -5567.0])
POST = (260.0, 1920.0)
HEAVY = (0x08000208, 0x00000447, 0x80000589)
BOB = 9
BARS = (1600, 2000, 2500, 3000, 3500, 4000)


def load(run):
    zs, nxt = [], None
    for f in sorted(glob.glob(str(Path(run) / "telem" / "t*.npz"))):
        k = int(Path(f).stem[1:])
        if nxt is not None and k != nxt:
            break
        with np.load(f) as z:
            zs.append({c: z[c] for c in ("level", "pos", "action", "stars")})
        nxt = k + len(zs[-1]["level"])
    return {c: np.concatenate([z[c] for z in zs]) for c in zs[0]} if zs else None


def visits(lv):
    m = np.r_[False, lv == BOB, False].astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def read(run, lo=0, hi=None, details=False):
    D = load(run)
    if D is not None and (lo > 0 or hi is not None):
        D = {k: v[lo:hi] for k, v in D.items()}
        D = D if len(D["level"]) else None
    if D is None:
        return {"run": str(run), "body_hours": 0.0}
    lv, pos, act, st = D["level"], D["pos"], D["action"].astype(np.int64), D["stars"].astype(np.int64)
    T, B = lv.shape
    tops, near, summit, held, grabs, stars, bob = [], [], 0, 0, 0, 0, 0
    wall, past, slope, entries, positioned_ticks = 0, 0, 0, 0, 0
    by_visit = []
    for b in range(B):
        for s, e in visits(lv[:, b]):
            if e - s < 20:
                continue
            p, a = pos[s:e, b], act[s:e, b]
            bob += e - s
            entries += 1
            positioned = a != 0
            positioned_ticks += int(positioned.sum())
            dist = np.where(positioned, np.linalg.norm(p - KING, axis=1), np.inf)
            nearest = int(dist.argmin()) if positioned.any() else None
            if nearest is not None:
                tops.append(float(p[positioned, 1].max()))
                near.append(float(dist[nearest]))
            X, Y, Z = p.T
            on_summit = bool((positioned & (np.hypot(X - KING[0], Z - KING[2]) < 1500) & (Y > 4000)).any())
            summit += on_summit
            hv = np.isin(a, HEAVY)
            held += bool(hv.any())
            grabs += int((hv[1:] & ~hv[:-1]).sum())
            stars += int(np.clip(np.diff(st[s:e, b]), 0, None).sum())
            up = positioned & (X > -2600) & (X < -300) & (Z > -6400) & (Z < -3200) & (Y > 900)
            m = np.r_[False, positioned & (Y < 900) & (X > -3900) & (X < -600) & (Z < -2600), False].astype(np.int8)
            contacts = []
            for c0, c1 in zip(np.flatnonzero(np.diff(m) == 1), np.flatnonzero(np.diff(m) == -1)):
                if c1 - c0 >= 10:
                    wall += 1
                    crossed = np.flatnonzero(Z[c0:c1] <= -3600)
                    cross = int(c0 + crossed[0]) if len(crossed) else None
                    reached = cross is not None and bool(up[cross:].any())
                    if cross is not None:
                        past += 1
                        slope += reached
                    if details:
                        contacts.append({"start": int(lo + s + c0), "stop": int(lo + s + c1), "pass": None if cross is None else int(lo + s + cross), "slope_after_pass": reached})
            if details:
                by_visit.append({"body": b, "start": int(lo + s), "stop": int(lo + e), "position_ticks": int(positioned.sum()), "wall": contacts,
                                 "nearest_king": round(float(dist[nearest]), 1) if nearest is not None else None,
                                 "nearest_tick": int(lo + s + nearest) if nearest is not None else None, "summit": on_summit})
    chomp = deaths = 0
    lp = Path(run) / "lives.jsonl"
    for L in (json.loads(x) for x in open(lp)) if lp.exists() else []:
        if L["why"] != "death" or not lo < L["end"] <= lo + T:
            continue
        b, e = L["body"], L["end"] - lo
        k = np.flatnonzero(lv[max(0, e - 300):e, b] == BOB)
        if len(k):
            q = pos[max(0, e - 300) + k[-1], b]
            deaths += 1
            chomp += bool(np.hypot(q[0] - POST[0], q[2] - POST[1]) < 1200)
    tops, near, bh = np.array(tops), np.array(near), T * B / 36000.0
    out = {"run": str(run), "body_hours": round(bh, 2), "bob_share": round(bob / max(T * B, 1), 3), "bob_visits": entries,
           "positioned_visits": len(near), "position_ticks": positioned_ticks,
           "top_median": round(float(np.median(tops)), 0) if len(tops) else None, "top_max": round(float(tops.max()), 0) if len(tops) else None,
           "nearest_king": round(float(near.min()), 0) if len(near) else None, "summit_visits": summit, "visits_holding_king": held, "grabs": grabs, "stars_in_bob": stars, "bob_deaths": deaths, "chomp_death_share": round(chomp / max(deaths, 1), 3),
           "wall_visits": wall, "past_wall": past, "past_share": round(past / max(wall, 1), 3), "slope_after_pass": slope, "bob_visits_per_bh": round(entries / max(bh, 1e-9), 3)}
    out |= {f"above_{y}": int((tops > y).sum()) for y in BARS}
    out |= {f"near_{r_}": int((near < r_).sum()) for r_ in (6000, 5000, 4000, 3000)}
    out |= {f"near_{r_}_per_bh": round(float((near < r_).sum()) / max(bh, 1e-9), 3) for r_ in (6000, 5000)}
    out |= {f"above_{y}_per_bh": round(float((tops > y).sum()) / max(bh, 1e-9), 3) for y in (2000, 3000, 4000)}
    if details:
        out.update(bodies=B, ticks=T, visits=by_visit)
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    details = "--visits" in args
    if details:
        args.remove("--visits")
    step = int(args.pop(args.index("--window") + 1)) if "--window" in args else 0
    if step:
        args.remove("--window")
    for r in args:
        if not step:
            print(json.dumps(read(r, details=details)))
            continue
        lo = 0
        while True:
            out = read(r, lo, lo + step, details=details)
            if out.get("body_hours", 0) == 0:
                break
            print(json.dumps({"from_tick": lo} | out))
            lo += step
