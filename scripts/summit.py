import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

KING = np.array([1636.0, 4242.0, -5567.0])
POST = (260.0, 1920.0)
HEAVY = (0x08000208, 0x00000447, 0x80000589)
BOB = 9
BARS = (1600, 2000, 2500, 3000, 3500, 4000)


def load(run, fields=("level", "pos", "action", "stars")):
    zs, nxt = [], None
    for f in sorted(Path(run).glob("telem/t*.npz")):
        k = int(f.stem[1:])
        if nxt is not None and k != nxt:
            break
        with np.load(f) as z:
            zs.append({c: z[c] for c in fields})
        nxt = k + len(zs[-1][fields[0]])
    return {c: np.concatenate([z[c] for z in zs]) for c in zs[0]} if zs else None


def visits(lv):
    m = np.r_[False, lv == BOB, False].astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def saved_king(path):
    data = path.read_bytes()
    if len(data) != 512:
        raise ValueError(f"incomplete SM64 save: {path}")
    earned = False
    for slot in range(0, 448, 112):
        for offset in (slot, slot + 56):
            block = data[offset:offset + 56]
            if block[52:54] == b"AD" and int.from_bytes(block[54:], "little") == sum(block[:54]) & 0xffff:
                earned |= bool(block[8] & 1 and block[12] & 1)
                break
        else:
            raise ValueError(f"both copies of slot {slot // 112} are invalid: {path}")
    return earned


def exam_result(run, D, initial):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    meta = json.loads((run / "meta.json").read_text())
    if not (cfg["frozen"] and cfg["rt"]) or any(cfg.get(k) for k in ("legacy_boot", "pool", "follow", "reader_from", "hints", "training_instrument")):
        raise ValueError("the star exam requires frozen real-time play from power-on")
    ticks, bodies = D["level"].shape
    if (ticks, bodies) != (meta["ticks"], cfg["envs"]) or not (run / "telem/t00000000.npz").is_file():
        raise ValueError("telemetry does not cover the full set of starts")
    if initial and saved_king(initial):
        raise ValueError("the King star was already present at power-on")
    digest = hashlib.sha256(initial.read_bytes()).hexdigest() if initial else None
    if cfg.get("starting_saves") != [digest] * bodies:
        raise ValueError("supply the original save matching the recorded starting_saves")
    earned = [b for b in range(bodies) if saved_king(run / "sims" / f"sim{b}" / "sm64_save_file.bin")]
    course = D["level"] == BOB
    dance = course & np.isin(D["action"], [0x1302, 0x1303, 0x1904, 0x1307])
    pickup = dance & ~np.vstack([np.zeros(bodies, bool), dance[:-1]])
    pickup[1:] |= (D["stars"][1:] > D["stars"][:-1]) & course[:-1] & (D["action"][:-1] != 0) & ~dance[:-1]
    t, b = np.nonzero(pickup)
    rt = meta["rt"]
    rate, z = len(earned) / bodies, 1.959963984540054
    center = rate + z ** 2 / (2 * bodies)
    margin = z * (rate * (1 - rate) / bodies + z ** 2 / (4 * bodies ** 2)) ** 0.5
    interval = [round((center + sign * margin) / (1 + z ** 2 / bodies), 6) for sign in (-1, 1)]
    return {"seed": cfg["seed"], "power_ons": bodies, "king_star_saved_bodies": earned, "king_star_saved_rate": rate,
            "king_star_saved_wilson95": interval,
            "bob_star_pickups_for_film": [[int(i), int(k)] for k, i in zip(t, b)],
            "king_pickup_unresolved_bodies": sorted(set(map(int, b)) - set(earned)),
            "bodies_playing_bob": int((course & (D["action"] != 0)).any(0).sum()),
            "controller_seconds_per_body": rt["controller_intervals"] / bodies / rt["tick_hz"],
            "wall_seconds": meta["wall_seconds"], "frame_to_pad_ms": meta["frame_to_pad_ms"], "rt": rt}


def read(run, lo=0, hi=None, details=False, exam=False, initial=None):
    D = load(run)
    if D is not None and (lo > 0 or hi is not None):
        D = {k: v[lo:hi] for k, v in D.items()}
        D = D if len(D["level"]) else None
    if D is None:
        if exam:
            raise ValueError("the star exam has no recorded telemetry")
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
            stood = positioned & ((a & 0x800) == 0)
            positioned_ticks += int(positioned.sum())
            dist = np.where(stood, np.linalg.norm(p - KING, axis=1), np.inf)
            nearest = int(dist.argmin()) if stood.any() else None
            if nearest is not None:
                tops.append(float(p[stood, 1].max()))
                near.append(float(dist[nearest]))
            X, Y, Z = p.T
            on_summit = bool((stood & (np.hypot(X - KING[0], Z - KING[2]) < 1500) & (Y > 4000)).any())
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
    out = {"run": str(run), "body_hours": round(bh, 2), "bob_share": round(bob / max(T * B, 1), 3), "castle_share": round(float((lv == 6).mean()), 3),
           "moat_share": round(float(((lv == 16) & ((act & 0x1C0) == 0x0C0)).mean()), 3), "bob_visits": entries,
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
    if exam:
        out["frozen_exam"] = exam_result(run, D, initial)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--visits", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--window", type=int, default=0)
    mode.add_argument("--exam", action="store_true", help="score the saved King star per frozen real-time power-on")
    p.add_argument("--initial-save", type=Path, help="original save copied to every body; omit for blank starts")
    args = p.parse_args()
    step = args.window
    for r in args.runs:
        if not step:
            print(json.dumps(read(r, details=args.visits, exam=args.exam, initial=args.initial_save)))
            continue
        lo = 0
        while True:
            out = read(r, lo, lo + step, details=args.visits)
            if out.get("body_hours", 0) == 0:
                break
            print(json.dumps({"from_tick": lo} | out))
            lo += step
