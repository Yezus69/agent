import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bodyread import moat
from ladder import lives, resets


def rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def unique(data, key):
    result = {}
    for row in data:
        at = key(row)
        if at in result:
            raise ValueError(f"duplicate motion record {at}")
        result[at] = row
    return result


def telemetry(run):
    parts, end = [], 0
    for path in sorted((run / "telem").glob("t*.npz")):
        start = int(path.stem[1:])
        if start != end:
            raise ValueError(f"telemetry gap: expected {end}, found {start}")
        with np.load(path) as data:
            parts.append({key: data[key].copy() for key in ("level", "pos", "health", "action", "stars")})
        end += len(parts[-1]["level"])
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]} if parts else None


def rate(numerator, denominator, scale=1):
    return float(numerator * scale / denominator) if denominator else None


def motion(run):
    choices = rows(run / "body" / "motion_choices.jsonl")
    outcomes = rows(run / "body" / "motion_outcomes.jsonl")
    unique(choices, lambda row: (int(row["body"]), int(row["t"])))
    results = unique(outcomes, lambda row: (int(row["body"]), int(row["t"]), float(row["horizon"])))
    starts = [row for row in choices if int(row["t"]) == int(row["goal_start"])]
    seen = {int(row["body"]) for row in choices}
    attempts, bodies = [], []
    for row in starts:
        body, tick = int(row["body"]), int(row["t"])
        outcome = results.get((body, tick, 1.0))
        item = {"body": body, "t": tick, "goal_id": int(row["goal_id"]), "valid": outcome is not None}
        if outcome is not None:
            goal, target = np.asarray(row["goal"], float), np.asarray(outcome["target"], float)
            if goal.shape != (70,) or target.shape != (70,) or not np.isfinite([goal, target]).all():
                raise ValueError("invalid motion goal or outcome")
            if int(outcome["end_tick"]) <= tick or float(outcome["elapsed"]) < 1.0 - 1e-7:
                raise ValueError("premature motion outcome")
            item |= {"end_tick": int(outcome["end_tick"]), "elapsed": float(outcome["elapsed"]),
                     "mse": float(np.square(target - goal).mean()), "goal_energy": float(np.square(goal).mean()),
                     "target_energy": float(np.square(target).mean())}
        attempts.append(item)
    for body in sorted(seen):
        selected = [row for row in choices if int(row["body"]) == body]
        complete = [row for row in attempts if row["body"] == body and row["valid"]]
        attempted = [row for row in attempts if row["body"] == body]
        groups = {(int(row["goal_start"]), int(row["goal_id"])) for row in selected}
        bodies.append({"body": body, "choices": len(selected), "goal_periods_with_choice": len(groups),
                       "attempts": len(attempted), "outcomes": len(complete), "missing_outcomes": len(attempted) - len(complete),
                       "choice_changes": sum(int(row["choice"]) != 0 for row in selected),
                       "pad_changes": sum(not np.array_equal(row["pad"], row["candidates"][0][0]) for row in selected),
                       "mse": float(np.mean([row["mse"] for row in complete])) if complete else None,
                       "mse_sum": float(sum(row["mse"] for row in complete)),
                       "goal_energy": float(np.mean([row["goal_energy"] for row in complete])) if complete else None,
                       "seen_min": min(int(row["seen"]) for row in selected), "seen_max": max(int(row["seen"]) for row in selected)})
    completed = [row for row in attempts if row["valid"]]
    means = [row["mse"] for row in bodies if row["mse"] is not None]
    return {"bodies": bodies, "attempts": attempts, "summary": {"choice_rows": len(choices), "outcome_rows": len(outcomes),
            "goal_start_attempts": len(attempts), "complete_attempts": len(completed),
            "coverage": rate(len(completed), len(attempts)), "mse_pooled": float(np.mean([row["mse"] for row in completed])) if completed else None,
            "mse_mean_of_bodies": float(np.mean(means)) if means else None,
            "choice_changes": sum(row["choice_changes"] for row in bodies),
            "choice_change_share": rate(sum(row["choice_changes"] for row in bodies), len(choices)),
            "pad_changes": sum(row["pad_changes"] for row in bodies),
            "pad_change_share": rate(sum(row["pad_changes"] for row in bodies), len(choices)),
            "goal_periods_without_start_choice": sum(row["goal_periods_with_choice"] - row["attempts"] for row in bodies)}}


def gameplay(run):
    data = telemetry(run)
    if data is None:
        return {"available": False, "bodies": []}
    ticks, n = data["level"].shape
    restarts = resets(run, n)
    bodies = []
    for body in range(n):
        observed = {key: value[:, body:body + 1] for key, value in data.items()}
        bounds = [0] + sorted(set(t for t in restarts[body] if 0 < t < ticks)) + [ticks]
        water = [row for start, end in zip(bounds, bounds[1:])
                 for row in moat({key: value[start:end] for key, value in observed.items()}, max(1, int(np.ceil((end - start) / 9000))))]
        act, hp = data["action"][:, body].astype(np.int64), data["health"][:, body].astype(int)
        alive = (act != 0) & (hp >= 0x100)
        death = (hp[:-1] >= 0x100) & (hp[1:] < 0x100) & (act[1:] != 0)
        death[np.asarray(bounds[1:-1], int) - 1] = False
        life = lives(data["level"][:, body], data["pos"][:, body], hp, act, restarts[body])
        stars = data["stars"][:, body].astype(int)
        bodies.append({"body": body, "ticks": ticks, "valid_ticks": int((act != 0).sum()), "alive_ticks": int(alive.sum()),
                       "deaths": int(death.sum()), "water_ticks": sum(row["moat_ticks"] for row in water),
                       "water_exits": sum(row["moat_exits"] for row in water), "restarts": len(restarts[body]),
                       "castle_any": int(any(row["deepest"] >= 2 for row in life)),
                       "castle_before_first_death": int(bool(life) and life[0]["deepest"] >= 2),
                       "painting_room_any": int(any(row["deepest"] >= 3 for row in life)),
                       "course_any": int(any(row["deepest"] >= 4 for row in life)),
                       "stars_start": int(stars[0]), "stars_max": int(stars.max()), "stars_gain": int(max(0, stars.max() - stars[0]))})
    sums = {key: sum(row[key] for row in bodies) for key in bodies[0] if key != "body"}
    summary = sums | {"bodies": n, "body_hours": sums["ticks"] / 36000,
                      "alive_body_hours": sums["alive_ticks"] / 36000, "water_body_hours": sums["water_ticks"] / 36000,
                      "water_exits_per_water_hour": rate(sums["water_exits"], sums["water_ticks"], 36000),
                      "deaths_per_alive_hour": rate(sums["deaths"], sums["alive_ticks"], 36000),
                      "castle_body_share": sums["castle_any"] / n, "painting_room_body_share": sums["painting_room_any"] / n}
    return {"available": True, "summary": summary, "bodies": bodies}


def latency(run):
    logs = [row for row in rows(run / "log.jsonl") if "ftp_p99" in row]
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    keys = ("tick", "minutes", "tps", "ftp_p50", "ftp_p99", "ftp_max", "cap_99", "misses", "timed", "held_intervals", "controller_intervals")
    return {"windows": [{key: row[key] for key in keys if key in row} for row in logs], "deadline": meta.get("deadline"),
            "frozen": meta.get("frozen"), "source_checkpoint": meta.get("learner")}


def camera(run):
    path = run / "trace.bin"
    if not path.exists():
        return {"available": False}
    dtype = np.dtype([("tick", "<i8"), ("body", "<i2"), ("src", "u1"), ("ptick", "<i8"), ("pver", "<i4"), ("ver", "<i4"), ("pad", "i1", (9,))])
    if path.stat().st_size % dtype.itemsize:
        raise ValueError("partial sent-pad trace")
    trace = np.fromfile(path, dtype)
    return {"available": True, "source": "sent pads; SM64 camera factors 4:8", "bodies": [
        {"body": int(body), "pads": int((trace["body"] == body).sum()),
         "camera_pads": int((trace["pad"][trace["body"] == body, 4:8] != 0).any(1).sum()),
         "camera_share": float((trace["pad"][trace["body"] == body, 4:8] != 0).any(1).mean())}
        for body in np.unique(trace["body"])]}


def bootstrap(arms, draws, seed):
    rng, samples, estimates, counts = np.random.default_rng(seed), {}, {}, {}
    for name, arm in arms.items():
        samples[name], estimates[name], counts[name] = {}, {}, {}
        motion_rows = [row for row in arm["motion"]["bodies"] if row["mse"] is not None]
        if motion_rows:
            x = np.asarray([row["mse"] for row in motion_rows])
            index = rng.integers(0, len(x), (draws, len(x)))
            samples[name]["motion_mse"] = x[index].mean(1)
            estimates[name]["motion_mse"] = float(x.mean())
            counts[name]["motion_mse"] = len(x)
        body = arm["gameplay"]["bodies"]
        if body:
            index = rng.integers(0, len(body), (draws, len(body)))
            for key, numerator, denominator, scale in (("water_exit_rate", "water_exits", "water_ticks", 36000),
                                                      ("death_rate", "deaths", "alive_ticks", 36000),
                                                      ("castle_share", "castle_any", None, 1),
                                                      ("painting_room_share", "painting_room_any", None, 1)):
                x = np.asarray([row[numerator] for row in body], float)
                d = np.ones(len(body)) if denominator is None else np.asarray([row[denominator] for row in body], float)
                den = d[index].sum(1)
                samples[name][key] = np.divide(x[index].sum(1) * scale, den, out=np.full(draws, np.nan), where=den > 0)
                estimates[name][key] = rate(x.sum(), d.sum(), scale)
                counts[name][key] = len(body)
    comparisons = {}
    for name in samples:
        comparisons[name] = {}
        for reference in samples:
            if name == reference:
                continue
            comparisons[name][reference] = {}
            for key in samples[name].keys() & samples[reference].keys():
                difference = samples[name][key] - samples[reference][key]
                valid = difference[np.isfinite(difference)]
                a, b = estimates[name][key], estimates[reference][key]
                enough = counts[name][key] >= 2 and counts[reference][key] >= 2
                comparisons[name][reference][key] = {"difference": a - b if a is not None and b is not None else None,
                    "ci95": np.quantile(valid, [.025, .975]).tolist() if len(valid) and enough else None,
                    "valid_draws": len(valid), "bodies": [counts[name][key], counts[reference][key]]}
    return {"unit": "body", "method": "independent body bootstrap; motion is mean per body; gameplay is ratio of summed counts and exposure",
            "draws": draws, "seed": seed, "estimates": estimates, "contrasts": comparisons}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", action="append", required=True)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=82743)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    arms = {}
    for spec in args.arm:
        name, source = spec.split("=", 1)
        if name in arms:
            raise ValueError(f"duplicate arm {name}")
        run = Path(source).resolve()
        arms[name] = {"run": str(run), "motion": motion(run), "gameplay": gameplay(run), "latency": latency(run), "camera": camera(run)}
    report = {"scope": "Sealed evaluation only. Motion reproduction is not gameplay or a rung pass. No telemetry enters control, fitting, targets or checkpoint selection.",
              "motion_attempt": "Only choices exactly at goal_start, joined to the 1-second realized outcome by body and start tick; missing outcomes remain in the coverage denominator.",
              "arms": arms, "bootstrap": bootstrap(arms, args.draws, args.seed)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({name: {"motion": arm["motion"]["summary"], "gameplay": arm["gameplay"].get("summary")} for name, arm in arms.items()}))


if __name__ == "__main__":
    main()
