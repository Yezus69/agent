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


def prefix(near, n=None, *, stop_at_tip=False):
    n = near.shape[1] if n is None else n
    prev = np.zeros(n, bool)
    prev[0] = True
    idx = np.arange(n) + 1
    best = when = 0
    i = -1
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
        if stop_at_tip and prev[-1]:
            break
    return best, when, bool(i>=0 and prev[-1]), max(i,0)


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


def donor_history(actor, cfg, ticks, lives, masks):
    n = cfg["envs"]
    history = np.full((ticks,n), -2, np.int32)
    folder = actor.parent / "tapes"
    if masks:
        folder = Path(masks) / actor.parent.name
    elif not folder.is_dir() and cfg.get("pool"):
        folder = Path(cfg["pool"])
    sources = sorted(folder.glob(actor.name + "-*"))
    if len(sources) > 1:
        raise ValueError(f"{actor}: multiple donor tape generations")
    if not sources:
        return history
    src = sources[0]
    if masks:
        for f in sorted(src.glob("s*-*.npz")):
            lo,hi = map(int,f.stem[1:].split("-"))
            if lo >= ticks:
                break
            with np.load(f) as a:
                take = min(hi,ticks) - lo
                history[lo:lo+take] = np.where(a["lit"][:take], a["lid"][:take], -1)
    else:
        head = np.load(src/"head.npy",mmap_mode="r")
        lit, lid = (np.load(src/(k+".npy"),mmap_mode="r") for k in ("lit","lid"))
        t, cap = int(head[0]), len(lit)
        lo, hi = max(0,t-cap+1), min(ticks,t)
        if lo < hi:
            idx = np.arange(lo, hi) % cap
            history[lo:hi] = np.where(lit[idx],lid[idx],-1)
            if int(head[0])-cap >= lo:
                raise ValueError(f"{src}: donor history wrapped during read")
    for e in lives:
        if e["why"] == "restart" and e["end"] < ticks:
            history[e["end"],e["body"]] = -1
    return history


def endpoints(parts, stops, routes, history, endings, level, pos, valid):
    root = parts[0]
    t, g, d, b = root["tick"], root["g"], root["d"], root["body"]
    ends = endings[d]
    slot = np.searchsorted(ends,g,side="right")
    closed = slot < len(ends) and ends[slot] <= t
    last = ends[slot] if closed else t
    result = dict(identified=False,closed=bool(closed))
    if history is None:
        return result
    suffix = history[g:last,d]
    known = np.flatnonzero(suffix >= 0)
    if not len(known) or (suffix[known[-1]+1:] == -2).any():
        return result
    goal = int(g + known[-1])
    k = goal - 1
    result.update(identified=True, goal_tick=goal, donor_ticks=goal-g,physical_readable=False)
    if k < 0 or not valid[k,d]:
        return result
    result["physical_readable"] = True
    end = parts[-1]["last"]
    rx = slice(t-1,end)
    if end < t:
        result["physical_readable"] = False
        return result
    eligible = valid[rx,b] & (level[rx,b] == level[k,d])
    near = eligible & (np.linalg.norm(pos[rx,b]-pos[k,d], axis=1) <= RADIUS)
    first_end = parts[stops[1]-1]["last"]
    uninterrupted = routes[0]
    aligned = uninterrupted["anchor"] and g + round(10*uninterrupted["donor_seconds"]) >= goal
    def can_finish(r, a, end_event):
        start = r["fork_goal"] - 1
        anchored = r["anchor"] and start <= k and np.searchsorted(ends,start+1,side="right") == slot
        if not anchored:
            return False
        if start+round(10*r["donor_seconds"]) >= k:
            return True
        begin = parts[a]["end"]-1
        last_obs = end_event["last"]
        if begin >= last_obs or not near[max(0,begin+1-t):max(0,last_obs+1-t)].any():
            return False
        donor = pos[start:k+1,d]
        if ((history[start+1:k+2,d]<0).any() or not valid[start:k+1,d].all() or
            (level[start:k+1,d]!=level[k,d]).any() or (moves(donor)>2*RADIUS).any()):
            return False
        def proximity():
            for i in range(begin,last_obs):
                if not valid[i,b] or level[i,b]!=level[k,d] or i>begin and np.linalg.norm(pos[i,b]-pos[i-1,b])>2*RADIUS:
                    return
                yield np.linalg.norm(donor-pos[i,b],axis=1)<=RADIUS
        return prefix(proximity(),len(donor),stop_at_tip=True)[2]
    walked = [can_finish(r,a,parts[b_-1]) for r,a,b_ in zip(routes,stops,stops[1:])]
    reached = bool(near.any())
    result.update(near=reached, already=bool(near[0]), entered=bool(eligible[0] and not near[0] and reached),
                  uninterrupted_visit=bool(near[:max(0,first_end-t+1)].any()), issued=any(e["g"]==goal for e in parts),
                  aligned=bool(walked[0]), aligned_any_segment=any(walked), ordered_to_assigned=bool(aligned),
                  enters_from_outside=bool(eligible[0] and not near[0]))
    return result


def actor_rows(actor, minutes, *, ticks=None, start_tick=0, masks=None):
    cfg = json.loads((actor / "config.json").read_text())
    ticks, elapsed = cut(actor, minutes) if ticks is None else (ticks,None)
    if not 0 <= start_tick < ticks:
        raise ValueError("invalid exposure interval")
    n = cfg["envs"]
    level, pos, valid = tape(actor, n, ticks)
    lives = defaultdict(list)
    life_rows = list(records(actor / "lives.jsonl"))
    for e in life_rows:
        lives[e["body"]].append(e["end"])
    for ends in lives.values():
        if any(y < x for x,y in zip(ends, ends[1:])):
            raise ValueError(f"{actor}: mixed life streams")
    history = donor_history(actor,cfg,ticks,life_rows,masks)
    events, seen, attempts = defaultdict(list), set(), defaultdict(list)
    commanded_ticks = recovery_ticks = 0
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
        if e["arm"] == "commanded":
            commanded_ticks += max(0,end-max(start,start_tick))
        if e["tick"] >= start_tick:
            attempts[e["source"],arm].append(result)
        events[body].append(e)
    routes = defaultdict(list)

    def finish(group, censored):
        if not group or group[0]["source"] != "fork" or group[0]["tick"] < start_tick:
            return
        stops = [0] + [j for j,e in enumerate(group[1:],1) if group[j-1]["why"] == "timeout"] + [len(group)]
        segments = [route(group[a:b],level,pos,valid,censored and b == len(group)) for a,b in zip(stops,stops[1:])]
        main = segments[0]
        for j,r in zip(stops[1:-1],segments[1:]):
            missed = group[j-1]["g"]
            ends = lives[r["donor"]]
            same = np.searchsorted(ends,r["fork_goal"],side="right") == np.searchsorted(ends,missed,side="right")
            r["beyond_miss"] = bool(same and r["anchor"] and r["fork_goal"] + round(10*r["donor_seconds"]) > missed)
        main["recovered"] = len(segments)-1
        main["recovered_onward"] = any(r["beyond_miss"] and r["verified"]>0 for r in segments[1:])
        main["reacquired"] = sum(r["root_arrived"] and r["anchor"] for r in segments[1:])
        main["rewinds"] = sum(group[j]["g"] < group[j-1]["g"] for j in stops[1:-1])
        main["stalls"] = sum(group[j]["g"] == group[j-1]["g"] for j in stops[1:-1])
        main["family_seconds"] = (group[-1]["end"]-group[0]["tick"])/10
        main["donor_life_changes"] = sum(int(np.searchsorted(lives[group[j]["d"]],group[j]["g"],side="right") !=
                                         np.searchsorted(lives[group[j]["d"]],group[j-1]["g"],side="right")) for j in stops[1:-1])
        main["family_stop"] = "right_censored" if censored else segments[-1]["actor_stop"]
        main["endpoint"] = endpoints(group,stops,segments,history,lives,level,pos,valid)
        routes[group[0]["arm"]].append(main)
        routes["recovery"].extend(segments[1:])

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
                recovering = cfg.get("goal_recover",0) and prev["why"]=="timeout"
                same_life = np.searchsorted(lives[d],e["g"],side="right") == np.searchsorted(lives[d],prev["g"],side="right")
                if (group[0]["source"] != "fork" or prev["arm"]!="commanded" or prev["end"] != e["tick"]
                    or e["d"] != prev["d"] or e["depth"] != len(group) or
                    not recovering and (prev["why"]!="arrived" or e["g"] <= prev["g"] or not same_life)):
                    raise ValueError(f"{actor}: discontinuous donor chain {e}")
                if recovering:
                    recovery_ticks += max(0,e["end"]-max(e["tick"],start_tick))
                    if e["tick"] >= start_tick:
                        attempts["recovery",e["arm"]].append(e["m"])
                group.append(e)
                continue
            finish(group,False)
            group = [e]
        if group:
            last = group[-1]
            could_continue = (last["why"]=="arrived" or cfg.get("goal_recover") and last["why"]=="timeout") and last["end"]+cfg["goal_dead"] >= ticks and group[0]["arm"] == "commanded"
            finish(group,bool(could_continue or last["why"]=="shutdown"))
    return attempts, routes, dict(ticks=ticks, start_tick=start_tick, bodies=n, log_wall_minutes=elapsed, body_hours=(ticks-start_tick)*n/36000,commanded_ticks=commanded_ticks,recovery_ticks=recovery_ticks)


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


def recovery_summary(rows):
    return dict(attempts=len(rows), visual_arrivals=sum(r["root_arrived"] for r in rows),
                physical_reanchors=sum(r["anchor"] for r in rows), followed_beyond_anchor=sum(r["verified"]>0 for r in rows),
                issued_successor=sum(r["assigned"]>0 for r in rows), confirmed_two=sum(r["verified"]>=2 for r in rows),
                beyond_miss=sum(r["beyond_miss"] for r in rows), beyond_miss_and_onward=sum(r["beyond_miss"] and r["verified"]>0 for r in rows),
                units_given_anchor=quantiles([r["donor_units"] for r in rows if r["anchor"]]), stops=dict(Counter(r["stop"] for r in rows)), actor_stops=dict(Counter(r["actor_stop"] for r in rows)),
                donor_units=quantiles([r["donor_units"] for r in rows]), donor_seconds=quantiles([r["donor_seconds"] for r in rows]))


def endpoint_summary(rows):
    spans = [r["endpoint"] | {"actor":r["actor"],"body":r["body"]} for r in rows]
    out = {}
    for label, es in (("all",spans),("closed_life",[e for e in spans if e["closed"]]),("still_live",[e for e in spans if not e["closed"]])):
        read = [e for e in es if e["identified"] and e["physical_readable"]]
        out[label] = dict(forks=len(es),followers=len({(e["actor"],e["body"]) for e in es}),
                          followers_visiting=len({(e["actor"],e["body"]) for e in read if e["near"]}),
                          followers_entered=len({(e["actor"],e["body"]) for e in read if e["entered"]}),
                          aligned_from_outside=sum(e["aligned"] and e["enters_from_outside"] for e in read),
                          aligned_already=sum(e["aligned"] and e["already"] for e in read),
                          followers_aligned=len({(e["actor"],e["body"]) for e in read if e["aligned"]}),
                          followers_aligned_any_segment=len({(e["actor"],e["body"]) for e in read if e["aligned_any_segment"]}),
                          identified=sum(e["identified"] for e in es), readable=len(read),
                          donor_ticks=quantiles([e["donor_ticks"] for e in read]),
                          **{k:sum(e[k] for e in read) for k in ("near","already","enters_from_outside","entered","uninterrupted_visit","ordered_to_assigned",
                                                                 "issued","aligned","aligned_any_segment")})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--minutes",type=float)
    p.add_argument("--out",type=Path)
    p.add_argument("--masks",type=Path,help="directory of captured per-actor lit/lid slices")
    a = p.parse_args()
    actors = [a.run] if (a.run/"config.json").exists() else sorted(v for v in a.run.glob("A[0-9]*") if v.is_dir() and v.name[1:].isdigit())
    if not actors:
        p.error("expected an actor or a run with actor directories")
    attempts, routes, scopes = defaultdict(list), defaultdict(list), {}
    for actor in actors:
        rows, tracks, scopes[actor.name] = actor_rows(actor,a.minutes,masks=a.masks)
        for k, v in rows.items():
            attempts[k].extend(v)
        for k, v in tracks.items():
            routes[k].extend(v)
    arms = sorted({"commanded","watched"} | {arm for _,arm in attempts})
    report = dict(run=str(a.run), actors=scopes, radius=RADIUS, ticks_per_game_second=10,
                  distances={s:{arm:attempt_summary(attempts[s,arm]) for arm in arms} for s in (*SOURCES,"recovery")},
                  chains={arm:chain_summary(routes[arm]) for arm in arms}, recoveries=recovery_summary(routes["recovery"]),
                  root_families={arm:dict(recovered=sum(r["recovered"]>0 for r in routes[arm]), reacquired=sum(r["reacquired"]>0 for r in routes[arm]),
                                          resumed_onward=sum(r["recovered_onward"] for r in routes[arm]),rewinds=sum(r["rewinds"] for r in routes[arm]),stalls=sum(r["stalls"] for r in routes[arm]),
                                          duration_seconds=quantiles([r["family_seconds"] for r in routes[arm]]),donor_life_changes=sum(r["donor_life_changes"] for r in routes[arm]),
                                          stops=dict(Counter(r["family_stop"] for r in routes[arm])),endpoints=endpoint_summary(routes[arm])) for arm in arms},
                  method="Distances pair each same-level assignment with its minimum over all valid same-level frames through the last checked observation. min_units_all_readable also includes attempts entering the level later. Continuous minima and outside_entered stop at gaps, level changes or a step exceeding two radii. raw_outside_entered requires only consecutive same-level rows. Death/dark/restart endpoints are excluded throughout. A root fork's matched donor start tick is unlogged. Chain progress begins at its first goal and measures the longest continuously aligned donor prefix within radius, in order in both trajectories, through each handoff. Physical histories use observation t = telemetry row t-1. Units are donor path length. Donor seconds measure the verified path prefix. Followed seconds measure receiver time covered continuously, and follower seconds to progress measures its first attainment of the furthest prefix. The net lower bound subtracts two radii from peak donor displacement. A missing chain arm has zero offered chains. A timeout breaks the original chain. Its recovery is a separate segment anchored only once the newly assigned goal is visually and physically reached. Recovered distances never bridge the missed interval. A donor endpoint is the latest lit, non-restart same-life frame available strictly before the root assignment. Closed lives and still-live donors are reported separately. Near counts any 100-unit visit during the root family. Aligned requires the continuously verified original path to reach that donor tick. Missing donor tape history stays unidentified. Final unfinished histories give observed lower bounds.")
    result = json.dumps(report,indent=2,allow_nan=False)+"\n"
    if a.out:
        a.out.write_text(result)
    else:
        print(result,end="")


if __name__ == "__main__":
    main()
