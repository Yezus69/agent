import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np


RADIUS = 100.0
CUT = {"death", "dark", "restart", "life"}
SOURCES = ("fork", "chain", "past")


def records(path):
    if path.exists():
        with path.open() as f:
            for line in f:
                if line.endswith("\n"):
                    yield json.loads(line)


def quantiles(values):
    if not len(values):
        return {"n": 0}
    a = np.asarray(values, np.float64)
    q = np.quantile(a, [.25, .5, .75, .9, .95, 1.])
    return dict(n=len(a), mean=float(a.mean()), **dict(zip(("p25", "p50", "p75", "p90", "p95", "max"), q.tolist())))


def tape(actor, bodies, end):
    levels, xyz, tick = [], [], 0
    for path in sorted((actor / "telem").glob("t*.npz")):
        if tick >= end:
            break
        if int(path.stem[1:]) != tick:
            raise ValueError(f"{actor}: telemetry gap at {tick}")
        with np.load(path) as f:
            level, pos = f["level"], f["pos"]
        if pos.shape != (len(level), bodies, 3) or level.shape != (len(level), bodies):
            raise ValueError(f"{path}: invalid body or coordinate dimensions")
        take = min(len(level), end - tick)
        levels.append(level[:take])
        xyz.append(pos[:take])
        tick += take
    if tick != end or not end:
        raise ValueError(f"{actor}: {tick} telemetry rows published, need {end}")
    level, xyz = np.concatenate(levels), np.concatenate(xyz)
    valid = (level > 0) & np.isfinite(xyz).all(-1) & xyz.any(-1)
    return level, xyz, valid


def cut(actor, minutes):
    if minutes is None:
        return json.loads((actor / "meta.json").read_text())["ticks"], None
    for row in records(actor / "log.jsonl"):
        if row["minutes"] >= minutes:
            return row["tick"], row["minutes"]
    raise ValueError(f"{actor}: no complete log interval through {minutes} minutes")


class Measurement(NamedTuple):
    start: float | None
    least: float | None
    window: int
    first_inside: int | None
    crossing: bool
    at_end: bool
    pixel_tick: int | None
    interrupted_track: bool
    raw_least: float | None
    raw_crossing: bool


def moves(pos):
    return np.linalg.norm(np.diff(pos, axis=0), axis=1)


def distances(e, level, pos, valid):
    g, d, t, b = e["g"] - 1, e["d"], e["tick"] - 1, e["body"]
    w = slice(t, e["last"])
    pixel = e["hit"] - e["tick"] if e["hit"] >= 0 else None
    if g < 0 or not valid[g,d] or e["last"] <= t:
        return Measurement(None,None,0,None,False,False,pixel,False,None,False)
    path = pos[w,b]
    ok = valid[w,b] & (level[w,b] == level[g,d])
    dist = np.linalg.norm(path - pos[g,d], axis=1)
    at_end = bool(ok[-1] and dist[-1] <= RADIUS)
    raw_least = float(dist[ok].min()) if ok.any() else None
    raw_cross = bool((ok[:-1] & ok[1:] & (dist[:-1]>RADIUS) & (dist[1:]<=RADIUS)).any())
    if not ok[0]:
        return Measurement(None,None,0,None,False,at_end,pixel,False,raw_least,raw_cross)
    ok[1:] &= moves(path) <= 2*RADIUS
    gaps = np.flatnonzero(~ok)
    stop = gaps[0] if gaps.size else len(path)
    inside = dist[:stop] <= RADIUS
    hits = np.flatnonzero(inside)
    return Measurement(float(dist[0]),float(dist[:stop].min()),int(stop),int(hits[0]) if hits.size else None,
                       bool((~inside[:-1] & inside[1:]).any()),at_end,pixel,bool(gaps.size),raw_least,raw_cross)


def prefix(near):
    n = near.shape[1]
    prev = np.zeros(n, bool)
    prev[0] = True
    idx = np.arange(n) + 1
    best = when = 0
    for i, ok in enumerate(near):
        seed = prev.copy()
        if i:
            seed[1:] |= prev[:-1]
        active = np.maximum.accumulate(np.where(ok & seed, idx, 0)) > np.maximum.accumulate(np.where(ok, 0, idx))
        if not active.any():
            return best, when, False, max(0,i-1)
        furthest = int(np.flatnonzero(active)[-1])
        if furthest > best:
            best, when = furthest, i
        prev = active
    return best, when, bool(len(near) and prev[-1]), max(0,len(near)-1)


def route(parts, level, pos, valid, censored):
    root = parts[0]
    anchor, d, b = root["g"] - 1, root["d"], root["body"]
    row = dict(actor=root["actor"], body=b, donor=d, start=root["tick"], fork_goal=root["g"],
               assigned=len(parts)-1, root_arrived=root["why"]=="arrived", verified=0, donor_units=0., donor_seconds=0., follower_seconds_to_progress=0.,
               displacement_lower_bound=0., receiver_excursion_to_progress=0., followed_seconds=0., anchor=False, censored=censored, stop=root["why"],
               short_lags=sum(e["g"]-prev["g"] < 8 for prev,e in zip(parts,parts[1:])),
               actor_stop="no_next_offer" if parts[-1]["why"] == "arrived" else parts[-1]["why"])
    if root["why"] != "arrived":
        return row
    row["anchor"] = root["m"].at_end
    if len(parts) == 1 or not row["anchor"]:
        row["stop"] = "no_next_offer" if len(parts) == 1 else "off_anchor"
        return row
    row["stop"] = "no_next_offer"
    g = anchor
    for leg in parts[1:]:
        end = leg["g"] - 1
        donor = pos[g:end+1, d]
        recv = slice(leg["tick"]-1, leg["last"])
        ok = valid[g:end+1, d] & (level[g:end+1, d] == level[anchor, d])
        ok[1:] &= moves(donor) <= 2*RADIUS
        gaps = np.flatnonzero(~ok)
        if gaps.size:
            donor = donor[:gaps[0]]
        if not len(donor):
            row["stop"] = "donor_gap"
            break
        ds = np.linalg.norm(pos[recv, b, None] - donor[None], axis=-1)
        near = (ds <= RADIUS) & (valid[recv,b] & (level[recv,b] == level[anchor,d]))[:,None]
        gap = np.flatnonzero(moves(pos[recv,b]) > 2*RADIUS)
        if gap.size:
            near = near[:gap[0]+1]
        progress, when, aligned, last = prefix(near)
        row["followed_seconds"] = (leg["tick"]+last-root["end"])/10
        if progress:
            rows = donor[:progress+1]
            row["donor_units"] += float(np.linalg.norm(np.diff(rows.astype(np.float64), axis=0), axis=1).sum())
            row["donor_seconds"] = (g + progress - anchor) / 10
            row["follower_seconds_to_progress"] = (leg["tick"] + when - root["end"]) / 10
            upto = pos[root["end"]-1:leg["tick"]+when,b]
            row["receiver_excursion_to_progress"] = float(np.linalg.norm(upto - upto[0],axis=1).max())
            net = float(np.linalg.norm(rows-pos[anchor,d], axis=1).max())
            row["displacement_lower_bound"] = max(row["displacement_lower_bound"], net - 2*RADIUS)
        if gaps.size or gap.size or not aligned:
            row["stop"] = "unobserved_jump_or_level" if gap.size or (gaps.size and progress+1 == len(donor)) else "lost_alignment"
            break
        row["verified"] += 1
        if leg["why"] != "arrived":
            row["stop"] = leg["why"]
            break
        g = end
    return row


def actor_rows(actor, minutes):
    cfg = json.loads((actor / "config.json").read_text())
    ticks, elapsed = cut(actor, minutes)
    n = cfg["envs"]
    level, pos, valid = tape(actor, n, ticks)
    lives = defaultdict(list)
    for e in records(actor / "lives.jsonl"):
        lives[e["body"]].append(e["end"])
    for ends in lives.values():
        if any(y < x for x,y in zip(ends, ends[1:])):
            raise ValueError(f"{actor}: mixed life streams")
    events, seen, attempts = defaultdict(list), set(), defaultdict(list)
    for e in records(actor / "events.jsonl"):
        if e["kind"] != "reach" or e["end"] >= ticks:
            continue
        start, end, body, arm = e["tick"], e["end"], e["body"], e["arm"]
        if e["id"] in seen or e["source"] not in SOURCES or arm not in ("a","b","off","swap"):
            raise ValueError(f"{actor}: duplicate or invalid assignment {e}")
        seen.add(e["id"])
        slot = int(e.get("assigned", arm) == "b")
        g, d = e["goal_ticks"][slot], e["goal_bodies"][slot]
        if "goal_actors" in e and e["goal_actors"][slot] != actor.name:
            raise ValueError(f"{actor}: donor telemetry belongs to {e['goal_actors'][slot]}")
        if not 0 <= d < n or not 0 <= body < n or not 0 <= g < start or not 1 <= start <= end+int(e["why"]=="shutdown") or end > e["deadline"]:
            raise ValueError(f"{actor}: invalid clocks or body {e}")
        if e["why"] not in CUT | {"shutdown","timeout","arrived"}:
            raise ValueError(f"{actor}: unknown termination {e}")
        arm = "watched" if arm == "off" else "substituted" if arm == "swap" else "commanded"
        e = dict(e, actor=actor.name, arm=arm, g=g, d=d, last=end-int(e["why"] in CUT))
        result = distances(e,level,pos,valid)
        e["m"] = result
        attempts[e["source"],arm].append(result)
        events[body].append(e)
    routes = defaultdict(list)
    for body, stream in events.items():
        group = []
        for e in sorted(stream,key=lambda v:(v["tick"],v["id"])):
            if group and e["tick"] < group[-1]["end"]:
                raise ValueError(f"{actor}: overlapping commands for body {body}")
            if e["source"] == "chain":
                if not group:
                    raise ValueError(f"{actor}: orphan chain {e}")
                prev = group[-1]
                d = e["d"]
                if (group[0]["source"] != "fork" or prev["end"] != e["tick"] or prev["why"] != "arrived"
                    or e["d"] != prev["d"] or e["depth"] != len(group) or e["g"] <= prev["g"] or
                    np.searchsorted(lives[d],e["g"],side="right") != np.searchsorted(lives[d],prev["g"],side="right")):
                    raise ValueError(f"{actor}: discontinuous donor chain {e}")
                group.append(e)
                continue
            if group and group[0]["source"] == "fork":
                routes[group[0]["arm"]].append(route(group,level,pos,valid,False))
            group = [e]
        if group and group[0]["source"] == "fork":
            last = group[-1]
            could_continue = last["why"] == "arrived" and last["end"]+cfg["goal_dead"] >= ticks and group[0]["arm"] == "commanded"
            routes[group[0]["arm"]].append(route(group,level,pos,valid,could_continue or last["why"] == "shutdown"))
    return attempts, routes, dict(ticks=ticks, bodies=n, log_wall_minutes=elapsed, body_hours=ticks*n/36000)


def attempt_summary(rows):
    paired = [r for r in rows if r.start is not None]
    outside = [r for r in paired if r.start > RADIUS]
    ranges = {}
    for lo,hi in ((100,300),(300,600),(600,np.inf)):
        subset = [r for r in paired if lo < r.start <= hi]
        ranges[f"({lo},{hi}]"] = dict(n=len(subset),entered=sum(r.crossing for r in subset))
    return dict(outside_by_start_distance=ranges, attempts=len(rows), paired=len(paired), start_units=quantiles([r.start for r in paired]),
                min_units=quantiles([r.raw_least for r in paired]), min_units_all_readable=quantiles([r.raw_least for r in rows if r.raw_least is not None]),
                closing_units=quantiles([r.start-r.raw_least for r in paired]), continuous_min_units=quantiles([r.least for r in paired]),
                observed_seconds=quantiles([(r.window-1)/10 for r in paired]), inside_at_start=len(paired)-len(outside),
                started_outside=len(outside), outside_entered=sum(r.crossing for r in outside), raw_outside_entered=sum(r.raw_crossing for r in outside),
                raw_outside_within100=sum(r.raw_least <= RADIUS for r in outside),
                within100=sum(r.first_inside is not None for r in paired), crossed_into100=sum(r.crossing for r in paired),
                first_inside_before_8=sum(r.first_inside is not None and r.first_inside < 8 for r in paired),
                outside_entered_before_8=sum(r.first_inside is not None and r.first_inside < 8 for r in outside),
                pixels=sum(r.pixel_tick is not None for r in rows), pixel_before_8=sum(r.pixel_tick is not None and r.pixel_tick < 8 for r in rows),
                interrupted_tracks=sum(r.interrupted_track for r in paired))


def chain_summary(rows):
    started = [r for r in rows if r["assigned"]]
    furthest = max(started,key=lambda r:r["displacement_lower_bound"]) if started else None
    return dict(furthest_guaranteed_displacement=furthest, forks=len(rows), root_pixel_arrivals=sum(r["root_arrived"] for r in rows), entered_chains=len(started), anchored_chains=sum(r["anchor"] for r in started),
                censored_fork_histories=sum(r["censored"] for r in rows), verified_next=sum(r["verified"] >= 1 for r in started),
                issued_links=sum(r["assigned"] for r in started), donor_lag_under8=sum(r["short_lags"] for r in started),
                zero_receiver_motion_during_positive_prefix=sum(r["donor_seconds"]>0 and r["receiver_excursion_to_progress"]==0 for r in started),
                within50_during_positive_prefix=sum(r["donor_seconds"]>0 and r["receiver_excursion_to_progress"]<=50 for r in started),
                positive_prefix=sum(r["donor_seconds"]>0 for r in started), verified_two=sum(r["verified"] >= 2 for r in started), guaranteed_net_progress=sum(r["displacement_lower_bound"] > 0 for r in started),
                stops=dict(Counter(r["stop"] for r in started)), actor_stops=dict(Counter(r["actor_stop"] for r in started)),
                **{k:quantiles([r[k] for r in started]) for k in ("donor_units","donor_seconds","follower_seconds_to_progress","followed_seconds","displacement_lower_bound","receiver_excursion_to_progress","assigned","verified")})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--minutes",type=float)
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    actors = [a.run] if (a.run/"config.json").exists() else sorted(v for v in a.run.glob("A[0-9]*") if v.is_dir() and v.name[1:].isdigit())
    if not actors:
        p.error("expected an actor or a run with actor directories")
    attempts, routes, scopes = defaultdict(list), defaultdict(list), {}
    for actor in actors:
        rows, tracks, scopes[actor.name] = actor_rows(actor,a.minutes)
        for k, v in rows.items():
            attempts[k].extend(v)
        for k, v in tracks.items():
            routes[k].extend(v)
    arms = sorted({"commanded","watched"} | {arm for _,arm in attempts})
    report = dict(run=str(a.run), actors=scopes, radius=RADIUS, ticks_per_game_second=10,
                  distances={s:{arm:attempt_summary(attempts[s,arm]) for arm in arms} for s in SOURCES},
                  chains={arm:chain_summary(routes[arm]) for arm in arms},
                  method="Distances pair each same-level assignment with its minimum over all valid same-level frames through the last checked observation. min_units_all_readable also includes attempts entering the level later. Continuous minima and outside_entered stop at gaps, level changes or a step exceeding two radii. raw_outside_entered requires only consecutive same-level rows. Death/dark/restart endpoints are excluded throughout. A root fork's matched donor start tick is unlogged. Chain progress begins at its first goal and measures the longest continuously aligned donor prefix within radius, in order in both trajectories, through each handoff. Physical histories use observation t = telemetry row t-1. Units are donor path length. Donor seconds measure the verified path prefix. Followed seconds measure receiver time covered continuously, and follower seconds to progress measures its first attainment of the furthest prefix. The net lower bound subtracts two radii from peak donor displacement. A missing chain arm has zero offered chains. Final unfinished histories give observed lower bounds.")
    result = json.dumps(report,indent=2,allow_nan=False)+"\n"
    if a.out:
        a.out.write_text(result)
    else:
        print(result,end="")


if __name__ == "__main__":
    main()
