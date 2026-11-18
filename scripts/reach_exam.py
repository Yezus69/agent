import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


ARMS = ("a", "b", "off", "swap")
POINTS = ("start", "middle", "final", "shuffled", "gain3", "gain8", "steer5", "steer15")
FORK_SEPARATION = 300


def trajectories(run, ticks, bodies):
    levels = np.zeros((ticks, bodies), np.int16)
    poses = np.zeros((ticks, bodies, 3), np.float32)
    offset = 0
    for file in sorted((run / "telem").glob("t*.npz")):
        if int(file.stem[1:]) != offset:
            raise ValueError(f"non-contiguous telemetry at {file}")
        with np.load(file) as data:
            level, pos = data["level"], data["pos"]
            end = offset + len(level)
            if level.shape != (len(level), bodies) or pos.shape != (*level.shape, 3) or end > ticks:
                raise ValueError(f"unexpected telemetry shape at {file}")
            levels[offset:end], poses[offset:end] = level, pos
        offset = end
    if offset != ticks:
        raise ValueError(f"{run}: {offset} post-step telemetry rows for {ticks} decisions")
    valid = (levels > 0) & np.isfinite(poses).all(-1) & poses.any(-1)
    return levels, poses, valid


def arrivals(level, pos, valid, body, donors, goals, start, end):
    refs = np.array(goals) - 1
    if (refs < 0).any() or not valid[refs, donors].all():
        return False, False, False
    window = slice(start - 1, end)
    observable = valid[window, body, None] & (level[window, body, None] == level[refs, donors])
    inside = ((pos[window, body, None] - pos[refs, donors]) ** 2).sum(-1) <= 100 ** 2
    crosses = observable[:-1] & observable[1:] & ~inside[:-1] & inside[1:]
    return *crosses.any(0).tolist(), True


def read(run, plain):
    config = json.loads((run / "config.json").read_text())
    meta = json.loads((run / "meta.json").read_text())
    if not config.get("frozen") or not config.get("rt") or config.get("learn") or config.get("pool"):
        raise ValueError(f"{run}: expected frozen real-time play without a learner")
    bodies, ticks = config["envs"], meta["ticks"]
    level, pos, valid = trajectories(run, ticks, bodies)
    summary = {"run": str(run), "checkpoint": config["ckpt"], "gain": config.get("goal_gain", 1.0), "seed": config["seed"], "bodies": bodies,
               "ticks": ticks, "body_hours": ticks * bodies / 36000, "frame_to_pad_p95_ms": meta["frame_to_pad_ms"]["p95"]}
    scores = {s: np.zeros((bodies, 2), np.int64) for s in ("past", "fork", "separated")}
    course = (level == 9) & valid
    for_body = np.zeros(bodies, np.int64)
    for b in range(bodies):
        edges = np.flatnonzero(np.diff(np.r_[False, course[:, b], False]))
        for_body[b] = np.count_nonzero(edges[1::2] - edges[::2] >= 20)
    if plain:
        summary["course_entries"] = int(for_body.sum())
    counts = {s: defaultdict(Counter) for s in scores}
    reference_pairs = defaultdict(Counter)
    life_ends = defaultdict(list)
    lifelog = run / "lives.jsonl"
    if lifelog.exists():
        with lifelog.open() as events:
            for line in events:
                life = json.loads(line)
                life_ends[life["body"]].append(life["end"])
    sources = set()
    last = np.full(bodies, -1)
    events_file = run / "events.jsonl"
    if not plain or events_file.exists():
        with events_file.open() as events:
            for line in events:
                e = json.loads(line)
                if e["kind"] != "reach":
                    continue
                b, start, end = e["body"], e["tick"], e["end"]
                goals = e["goal_ticks"] if "goal_ticks" in e else (e["ta"], e["tb"])
                deadline = e["deadline"] if "deadline" in e else e["dead"]
                arm, why = e["arm"], e["why"]
                source = e.get("source", "past")
                donors = e["goal_bodies"] if source == "fork" else e.get("goal_bodies", [b, b])
                if (plain or source not in ("past", "fork") or arm not in ARMS or why not in ("arrived", "timeout", "death", "dark", "life", "restart", "shutdown")
                    or not 0 <= b < bodies or start < last[b] or start < 1 or len(goals) != 2 or len(donors) != 2
                    or not all(0 <= d < bodies for d in donors) or not all(0 <= g < start for g in goals)
                    or len(set(zip(donors, goals, strict=True))) != 2
                    or (source == "past" and (tuple(donors) != (b, b) or not all(30 <= start - g <= 100 for g in goals)))
                    or deadline != start + 100 or not start <= end <= min(deadline, ticks)
                    or (why in ("arrived", "timeout") and end != deadline)):
                    raise ValueError(f"{run}: invalid or overlapping assignment {e}")
                if source == "fork":
                    donor_lives = {(d, np.searchsorted(life_ends[d], g, side="right")) for d, g in zip(donors, goals, strict=True)}
                    if len(donor_lives) != 2 or (b, np.searchsorted(life_ends[b], start, side="right")) in donor_lives:
                        raise ValueError(f"{run}: fork needs two distinct stored lives outside the current life {e}")
                sources.add(source)
                last[b] = end
                assigned = e.get("assigned", arm)
                if assigned not in ("a", "b") or (arm in ("a", "b") and arm != assigned):
                    raise ValueError(f"{run}: missing or inconsistent intended goal in {e}")
                if why == "shutdown":
                    end = min(end, meta.get("last_goal_observation", ticks - 1))
                observed_end = end - (why in ("dark", "death", "life", "restart"))
                a, other, readable = arrivals(level, pos, valid, b, donors, goals, start, observed_end)
                if assigned == "b":
                    a, other = other, a
                signed = int(a) - int(other)
                groups = [source]
                if source == "fork":
                    refs = np.asarray(goals) - 1
                    if not readable:
                        distance_group = "unreadable"
                    elif level[refs[0], donors[0]] != level[refs[1], donors[1]]:
                        distance_group = "different_levels"
                    elif np.linalg.norm(np.diff(pos[refs, donors].astype(np.float64), axis=0)) >= FORK_SEPARATION:
                        distance_group = "separated"
                        groups.append(distance_group)
                    else:
                        distance_group = "closer"
                    reference_pairs[arm][distance_group] += 1
                for group in groups:
                    counts[group][arm].update(attempts=1, commanded=int(a), uncommanded=int(other), both=int(a and other),
                                              neither=int(not a and not other), unreadable=int(not readable), interrupted=int(end < deadline), signed=signed)
                    if arm in ("a", "b"):
                        scores[group][b] += signed, 1
    if not sources:
        sources.add("fork" if config.get("goal_exam") == 2 and not plain else "past")
    if "fork" in sources:
        sources.add("separated")
    for source in sorted(sources):
        body_scores = scores[source]
        arms = {k: dict(counts[source][k]) for k in ARMS if k in counts[source]}
        clusters = {(config["seed"] + (i << 16)) & 0xFFFFFFFF: s for i, s in enumerate(body_scores)}
        if source in ("fork", "separated"):
            clusters = {(config["seed"], bodies): body_scores.sum(axis=0)}
        report = summary | {"arms": arms}
        if source == "separated":
            report["reference_pairs"] = dict(reference_pairs)
        yield source, report, body_scores, clusters


def compare(rows, fork=False, roles=("start", "final", "shuffled")):
    if any(r not in rows for r in roles):
        return {"pass": None, "reason": "missing checkpoints: " + ", ".join(r for r in roles if r not in rows)}
    keys = sorted(rows["start"])
    if len(keys) < 2 or any(set(rows[r]) != set(keys) for r in roles[1:]):
        return {"pass": None, "reason": "need at least two matched actor fleets" if fork else "need matched power-on seed clusters"}
    values = np.array([[rows[r][k] for k in keys] for r in roles])
    rng = np.random.default_rng(18112026)
    with np.errstate(divide="ignore", invalid="ignore"):
        totals = values.sum(axis=1)
        means = totals[:, 0] / totals[:, 1]
        estimates = []
        for _ in range(100):
            draws = rng.integers(len(keys), size=(100, len(keys)))
            batch = values[:, draws].sum(axis=2)
            estimates.append(batch[:, :, 0] / batch[:, :, 1])
    samples = np.concatenate(estimates, axis=1)
    if not np.isfinite(samples).all() or not np.isfinite(means).all():
        return {"pass": None, "reason": "an arm has insufficient assigned attempts across seed clusters"}
    comparisons = {}
    for i, role in enumerate(roles):
        if i == 1:
            continue
        comparisons[f"{roles[1]}_minus_{role}"] = {"rate": float(means[1] - means[i]),
            "ci95": np.quantile(samples[1] - samples[i], [.025, .975]).tolist()}
    result = {("matched_fleets" if fork else "matched_power_ons"): len(keys), **comparisons}
    if roles == ("start", "final", "shuffled"):
        result["pass"] = bool(means[1] > 0 and all(v["ci95"][0] > 0 for v in comparisons.values()))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", metavar="role=actor_directory", help="start, middle, final, shuffled, gain3, gain8 or plain-ROLE; repeat for additional workers")
    args = ap.parse_args()
    all_runs, rows = defaultdict(list), defaultdict(dict)
    for item in args.runs:
        role, sep, path = item.partition("=")
        if not sep or role.removeprefix("plain-") not in POINTS:
            ap.error(f"unknown role or missing directory: {item}")
        for source, report, body_scores, clusters in read(Path(path), role.startswith("plain-")):
            if role in ("gain3", "gain8") and report["gain"] != int(role[4:]):
                ap.error(f"{role} has gain {report['gain']} at {path}")
            key = (source, role)
            if rows[key].keys() & clusters.keys():
                ap.error(f"duplicate {source} seed clusters in {role} at {path}")
            all_runs[key].append((report, body_scores))
            rows[key].update(clusters)

    def assemble(source):
        roles, by_role = {}, {}
        for key, actors in all_runs.items():
            if key[0] != source:
                continue
            role = key[1]
            runs, body_scores = zip(*actors, strict=True)
            scores = np.concatenate(body_scores)
            signed, n = map(int, scores.sum(axis=0))
            group = {"runs": runs, "power_ons": len(scores), "body_hours": sum(r["body_hours"] for r in runs)}
            if role.startswith("plain-"):
                group["course_entries_per_power_on"] = sum(r["course_entries"] for r in runs) / len(scores)
            else:
                group.update(attempts=n, signed_rate=signed / n if n else None, seeds_without_commands=int((scores[:, 1] == 0).sum()))
            if source == "separated":
                for field in ("arms", "reference_pairs"):
                    merged = defaultdict(Counter)
                    for run in runs:
                        for arm, counts in run[field].items():
                            merged[arm].update(counts)
                    group[field] = merged
            roles[role], by_role[role] = group, rows[key]
        fork = source in ("fork", "separated")
        contrasts = {role: compare(by_role, fork, ("start", role)) for role in ("final", "gain3", "gain8", "steer5", "steer15") if role in by_role and "start" in by_role}
        if source == "separated":
            return {"minimum_same_level_distance": FORK_SEPARATION, "roles": roles, "descriptive_vs_start": contrasts}
        return {"roles": roles, "primary": compare(by_role, fork), "descriptive_vs_start": contrasts}

    print(json.dumps(assemble("past") | {"fork": assemble("fork") | {"separated_references": assemble("separated")}}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
