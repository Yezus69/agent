import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


ARMS = ("a", "b", "off", "swap")
POINTS = ("start", "middle", "final", "shuffled")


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


def arrivals(level, pos, valid, goals, start, end):
    refs = np.array(goals) - 1
    if (refs < 0).any() or not valid[refs].all():
        return False, False, False
    window = slice(start - 1, end)
    observable = valid[window, None] & (level[window, None] == level[refs])
    inside = ((pos[window, None] - pos[refs]) ** 2).sum(-1) <= 100 ** 2
    crosses = observable[:-1] & observable[1:] & ~inside[:-1] & inside[1:]
    return *crosses.any(0).tolist(), True


def read(run, plain):
    config = json.loads((run / "config.json").read_text())
    meta = json.loads((run / "meta.json").read_text())
    if not config.get("frozen") or not config.get("rt") or config.get("learn") or config.get("pool"):
        raise ValueError(f"{run}: expected frozen real-time play without a learner")
    bodies, ticks = config["envs"], meta["ticks"]
    level, pos, valid = trajectories(run, ticks, bodies)
    summary = {"run": str(run), "checkpoint": config["ckpt"], "seed": config["seed"], "bodies": bodies,
               "ticks": ticks, "body_hours": ticks * bodies / 36000, "frame_to_pad_p95_ms": meta["frame_to_pad_ms"]["p95"]}
    scores = np.zeros((bodies, 2), np.int64)
    course = (level == 9) & valid
    for_body = np.zeros(bodies, np.int64)
    for b in range(bodies):
        edges = np.flatnonzero(np.diff(np.r_[False, course[:, b], False]))
        for_body[b] = np.count_nonzero(edges[1::2] - edges[::2] >= 20)
    if plain:
        summary["course_entries"] = int(for_body.sum())
    counts = {arm: Counter() for arm in ARMS}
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
                if (plain or arm not in ARMS or why not in ("arrived", "timeout", "death", "dark", "life", "restart", "shutdown")
                    or not 0 <= b < bodies or start < last[b] or start < 1 or len(goals) != 2 or goals[0] == goals[1]
                    or not all(g >= 0 and 30 <= start - g <= 100 for g in goals)
                    or deadline != start + 100 or not start <= end <= min(deadline, ticks)
                    or (why in ("arrived", "timeout") and end != deadline)):
                    raise ValueError(f"{run}: invalid or overlapping assignment {e}")
                last[b] = end
                assigned = e.get("assigned", arm)
                if assigned not in ("a", "b") or (arm in ("a", "b") and arm != assigned):
                    raise ValueError(f"{run}: missing or inconsistent intended goal in {e}")
                observed_end = end - (why in ("dark", "death", "life", "restart"))
                a, other, readable = arrivals(level[:, b], pos[:, b], valid[:, b], goals, start, observed_end)
                if assigned == "b":
                    a, other = other, a
                signed = int(a) - int(other)
                counts[arm].update(attempts=1, commanded=int(a), uncommanded=int(other), both=int(a and other),
                                   neither=int(not a and not other), unreadable=int(not readable), interrupted=int(end < deadline),
                                   signed=signed)
                if arm in ("a", "b"):
                    scores[b] += signed, 1
    summary["arms"] = {k: dict(c) for k, c in counts.items() if c}
    clusters = {(config["seed"] + (i << 16)) & 0xFFFFFFFF: s for i, s in enumerate(scores)}
    return summary, clusters


def compare(rows):
    roles = ("start", "final", "shuffled")
    if any(r not in rows for r in roles):
        return {"pass": None, "reason": "missing start, final or shuffled arm"}
    keys = sorted(rows["start"])
    if len(keys) < 2 or any(set(rows[r]) != set(keys) for r in roles[1:]):
        return {"pass": None, "reason": "need matched power-on seed clusters"}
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
    for i in (0, 2):
        comparisons[f"final_minus_{roles[i]}"] = {"rate": float(means[1] - means[i]),
            "ci95": np.quantile(samples[1] - samples[i], [.025, .975]).tolist()}
    return {"pass": bool(means[1] > 0 and all(v["ci95"][0] > 0 for v in comparisons.values())),
            "matched_power_ons": len(keys), **comparisons}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", metavar="role=actor_directory", help="start, middle, final, shuffled or plain-ROLE; repeat for additional workers")
    args = ap.parse_args()
    all_runs, rows = defaultdict(list), defaultdict(dict)
    for item in args.runs:
        role, sep, path = item.partition("=")
        if not sep or role.removeprefix("plain-") not in POINTS:
            ap.error(f"unknown role or missing directory: {item}")
        report, clusters = read(Path(path), role.startswith("plain-"))
        if rows[role].keys() & clusters.keys():
            ap.error(f"duplicate power-on seeds in {role} at {path}")
        all_runs[role].append(report)
        rows[role].update(clusters)
    result = {}
    for role, runs in all_runs.items():
        scores = np.array(list(rows[role].values()))
        signed, n = map(int, scores.sum(axis=0))
        result[role] = {"runs": runs, "power_ons": len(scores), "body_hours": sum(r["body_hours"] for r in runs)}
        if role.startswith("plain-"):
            result[role]["course_entries_per_power_on"] = sum(r["course_entries"] for r in runs) / len(scores)
        else:
            result[role].update(attempts=n, signed_rate=signed / n if n else None, seeds_without_commands=int((scores[:, 1] == 0).sum()))
    print(json.dumps({"roles": result, "primary": compare(rows)}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
