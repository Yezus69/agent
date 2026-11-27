import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.adapter.doom import BUTTONS
from couch.adapter.doom_senses import STILL

FIELDS = (
    "tick", "match", "life", "pos", "health", "armor", "frags", "kills",
    "deaths", "hits", "hits_taken", "damage", "damage_taken", "weapon", "ammo", "dead",
)


def load_telem(run):
    zs, nxt = [], None
    for f in sorted(Path(run).glob("telem/t*.npz")):
        k = int(f.stem[1:])
        if nxt is not None and k != nxt:
            break
        with np.load(f) as z:
            zs.append({c: z[c] for c in FIELDS if c in z.files})
        nxt = k + len(zs[-1]["dead"])
    return {c: np.concatenate([z[c] for z in zs]) for c in zs[0]} if zs else None


def load_actions(run, lo=0, hi=None):
    acts = []
    for f in sorted(glob.glob(str(Path(run) / "archive" / "a*.npz"))):
        t0 = int(Path(f).stem[1:])
        with np.load(f) as z:
            stride = int(z["stride"])
            a = np.asarray(z["act"])
            ts = t0 + np.arange(len(a)) * stride
            m = ts >= lo if hi is None else (ts >= lo) & (ts < hi)
            if m.any():
                acts.append(a[m])
    if acts:
        return np.concatenate(acts, axis=0)
    mp = Path(run) / "meta.json"
    if mp.exists():
        tp = json.loads(mp.read_text()).get("tape")
        if tp and (Path(tp) / "pad.npy").exists() and (Path(tp) / "head.npy").exists():
            head = np.load(Path(tp) / "head.npy")
            pad = np.load(Path(tp) / "pad.npy", mmap_mode="r")
            t_cur = int(head[0])
            oldest = max(0, t_cur - len(pad) + 1)
            a_lo = max(lo, oldest)
            a_hi = t_cur if hi is None else min(hi, t_cur)
            if a_hi > a_lo:
                rows = np.arange(a_lo, a_hi) % len(pad)
                return np.asarray(pad[rows])
    return None


def load_sensed_progress(run, lo=0, hi=None):
    run = Path(run)
    mp = run / "meta.json"
    lp = run / "log.jsonl"
    if lo == 0 and hi is None and mp.exists():
        ev = json.loads(mp.read_text()).get("events", {})
        if "progress" in ev:
            return float(np.sum(ev["progress"])), float(np.sum(ev.get("objective", 0.0))), float(np.sum(ev.get("hurt", 0.0)))
    if lp.exists():
        prog = obj = hurt = 0.0
        prev_t = 0
        for line in open(lp):
            r = json.loads(line)
            t = int(r.get("tick", 0))
            if t > lo and (hi is None or prev_t < hi):
                if hi is None or (prev_t >= lo and t <= hi):
                    frac = 1.0
                else:
                    ov = max(0, min(t, hi) - max(prev_t, lo))
                    frac = ov / max(1, t - prev_t)
                prog += float(r.get("progress", 0.0)) * frac
                obj += float(r.get("objective", 0.0)) * frac
                hurt += float(r.get("hurt", 0.0)) * frac
            prev_t = t
        return prog, obj, hurt
    return None, None, None


def read(run, lo=0, hi=None):
    D = load_telem(run)
    if D is None:
        return {"run": str(run), "body_hours": 0.0}
    T, B = D["dead"].shape
    hi_eff = T if hi is None else min(T, hi)
    if lo >= hi_eff:
        return {"run": str(run), "body_hours": 0.0}

    match = D["match"].astype(np.int64)
    life = D["life"].astype(np.int64)
    dead = D["dead"] > 0
    alive = ~dead
    pos = D["pos"].astype(np.float64)

    same_match = match[1:] == match[:-1]
    same_life = same_match & (life[1:] == life[:-1]) & alive[1:] & alive[:-1]

    def inc_monotonic(arr):
        a = arr.astype(np.int64)
        out = np.zeros_like(a)
        out[0] = np.maximum(0, a[0])
        if T > 1:
            out[1:] = np.where(a[1:] >= a[:-1], a[1:] - a[:-1], np.maximum(0, a[1:]))
        return out

    frags_arr = D["frags"].astype(np.int64)
    inc_frags = np.zeros_like(frags_arr)
    inc_frags[0] = frags_arr[0]
    if T > 1:
        inc_frags[1:] = np.where(same_match, frags_arr[1:] - frags_arr[:-1], frags_arr[1:])
    inc_pos_frags = np.maximum(0, inc_frags)
    inc_suicides = np.maximum(0, -inc_frags)

    inc_kills = inc_monotonic(D["kills"])
    inc_deaths = inc_monotonic(D["deaths"])
    inc_hits = inc_monotonic(D["hits"])
    inc_hits_taken = inc_monotonic(D["hits_taken"])
    inc_damage = inc_monotonic(D["damage"])
    inc_damage_taken = inc_monotonic(D["damage_taken"])

    step_dist = np.zeros((T, B), dtype=np.float64)
    if T > 1:
        dxy = np.hypot(pos[1:, :, 0] - pos[:-1, :, 0], pos[1:, :, 1] - pos[:-1, :, 1])
        step_dist[1:] = np.where(same_life & (dxy < 300.0), dxy, 0.0)
        bad_step = ~same_life | (dxy >= 300.0)
    else:
        bad_step = np.zeros((0, B), dtype=bool)

    telem_pick = np.zeros((T, B), dtype=np.int64)
    if T > 1:
        hp = D["health"].astype(np.int64)
        ar = D["armor"].astype(np.int64)
        wp = D["weapon"].astype(np.int64)
        am = D["ammo"].astype(np.int64)
        picked = same_life & ((hp[1:] > hp[:-1]) | (ar[1:] > ar[:-1]) | ((wp[1:] == wp[:-1]) & (am[1:] > am[:-1])))
        telem_pick[1:] = picked.astype(np.int64)

    new_life = np.zeros((T, B), dtype=np.int64)
    new_match = np.zeros((T, B), dtype=np.int64)
    if T > 1:
        new_life[1:] = ((life[1:] != life[:-1]) | (~same_match)).astype(np.int64)
        new_match[1:] = (~same_match).astype(np.int64)

    s = slice(lo, hi_eff)
    ticks_w = hi_eff - lo
    body_ticks = int(ticks_w * B)
    bh = body_ticks / 36000.0
    alive_ticks = int(alive[s].sum())
    alive_s = alive_ticks / 10.0

    frags = int(inc_frags[s].sum())
    pos_frags = int(inc_pos_frags[s].sum())
    suicides = int(inc_suicides[s].sum())
    kills = int(inc_kills[s].sum())
    deaths = int(inc_deaths[s].sum())
    hits = int(inc_hits[s].sum())
    hits_taken = int(inc_hits_taken[s].sum())
    damage_dealt = int(inc_damage[s].sum())
    damage_taken = int(inc_damage_taken[s].sum())
    telem_pickups = int(telem_pick[s].sum())
    lives = int(B + new_life[s].sum())
    matches = int(B + new_match[s].sum())
    dist = float(step_dist[s].sum())
    mean_speed_ups = dist / max(0.1, alive_s)

    stuck_frac = 0.0
    if ticks_w > 15:
        cs = np.concatenate([np.zeros((1, B), dtype=np.int64), np.cumsum(bad_step[lo:hi_eff - 1].astype(np.int64), axis=0)], axis=0)
        span_ok = (cs[15:] - cs[:-15]) == 0
        p_w = pos[s]
        disp15 = np.hypot(p_w[15:, :, 0] - p_w[:-15, :, 0], p_w[15:, :, 1] - p_w[:-15, :, 1])
        if span_ok.any():
            stuck_frac = float((span_ok & (disp15 < 32.0)).sum() / span_ok.sum())

    sensed_pickups, sensed_frags, sensed_hurt = load_sensed_progress(run, lo, None if hi is None else hi_eff)
    pickups = sensed_pickups if sensed_pickups is not None else float(telem_pickups)

    acts = load_actions(run, lo, None if hi is None else hi_eff)
    attack_rate = None
    still_rate = None
    btn_rates = None
    if acts is not None and len(acts) > 0:
        nb = acts.shape[-1] - 1
        still_rate = round(float((acts[..., 0] == STILL).mean()), 4)
        btn_rates = {BUTTONS[j]: round(float((acts[..., 1 + j] > 0).mean()), 4) for j in range(min(nb, len(BUTTONS)))}
        attack_rate = btn_rates.get("A")

    denom = max(bh, 1e-9)
    out = {
        "run": str(run),
        "ticks": int(ticks_w),
        "bodies": int(B),
        "body_ticks": body_ticks,
        "body_hours": round(bh, 4),
        "alive_ticks": alive_ticks,
        "alive_frac": round(alive_ticks / max(1, body_ticks), 4),
        "lives": lives,
        "matches": matches,
        "frags": frags,
        "pos_frags": pos_frags,
        "suicides": suicides,
        "kills": kills,
        "deaths": deaths,
        "hits": hits,
        "hits_taken": hits_taken,
        "damage_dealt": damage_dealt,
        "damage_taken": damage_taken,
        "pickups": round(pickups, 1),
        "telem_pickups": telem_pickups,
        "frags_per_bh": round(frags / denom, 3),
        "pos_frags_per_bh": round(pos_frags / denom, 3),
        "suicides_per_bh": round(suicides / denom, 3),
        "kills_per_bh": round(kills / denom, 3),
        "deaths_per_bh": round(deaths / denom, 3),
        "frag_to_death": round(frags / max(1, deaths), 4),
        "pos_frag_to_death": round(pos_frags / max(1, deaths), 4),
        "kill_to_death": round(kills / max(1, deaths), 4),
        "hits_per_bh": round(hits / denom, 2),
        "hits_taken_per_bh": round(hits_taken / denom, 2),
        "damage_dealt_per_bh": round(damage_dealt / denom, 1),
        "damage_taken_per_bh": round(damage_taken / denom, 1),
        "pickups_per_bh": round(pickups / denom, 2),
        "telem_pickups_per_bh": round(telem_pickups / denom, 2),
        "mean_speed_ups": round(mean_speed_ups, 2),
        "stuck_frac": round(stuck_frac, 4),
        "attack_rate": attack_rate,
        "still_rate": still_rate,
        "btn_rates": btn_rates,
    }
    if sensed_frags is not None:
        out["sensed_frags"] = round(sensed_frags, 1)
    if sensed_hurt is not None:
        out["sensed_hurt"] = round(sensed_hurt, 1)
    mp = Path(run) / "meta.json"
    if mp.exists():
        meta = json.loads(mp.read_text())
        if "frame_to_pad_ms" in meta:
            out["frame_to_pad_ms"] = meta["frame_to_pad_ms"]
        if "rt" in meta:
            out["rt"] = meta["rt"]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluation-only Doom telemetry summary (H1 strict)")
    p.add_argument("runs", nargs="+")
    p.add_argument("--window", type=int, default=0)
    args = p.parse_args()
    step = args.window
    for r in args.runs:
        if not step:
            print(json.dumps(read(r)))
            continue
        lo = 0
        while True:
            out = read(r, lo, lo + step)
            if out.get("body_hours", 0) == 0:
                break
            print(json.dumps({"from_tick": lo} | out))
            lo += step
