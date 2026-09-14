import numpy as np

from couch.memory.ledger import KIND
from couch.teacher.guards import SUCCESS


def segments(rows, replay, cfg):
    if rows is None:
        return []
    c, hz, out, counts = cfg["skills"], cfg["runtime"]["tick_hz"], [], {}
    seen = set()
    for r in rows[::-1]:
        schema, inst, end = int(r["schema_id"]), int(r["instance"]), int(r["t"])
        if (
            r["kind"] != KIND["completion"]
            or r["soft"]
            or r["confirmation"] not in (0, 1, 2)
            or r["success"] == SUCCESS.index("teacher_verify")
            or inst in seen
        ):
            continue
        if counts.get(schema, 0) >= c["per_schema"] or not (0 < inst < len(replay.goals)):
            continue
        start = max(0, end - c["segment_s"] * hz + 1)
        if end >= len(replay) or start >= end or replay.m["pre_pca"][start : end + 1].any():
            continue
        out.append((schema, start, end, inst))
        counts[schema] = counts.get(schema, 0) + 1
        seen.add(inst)
        if len(out) == c["max_segments"]:
            break
    return out


def windows(replay, starts, T):
    starts = np.asarray(starts, np.int64)
    idx = starts[:, None] + np.arange(T)
    out = {k: v[idx] for k, v in replay.m.items()}
    out.update(start=starts, hz0=replay.hz[starts // 16].copy(), hz0_valid=replay.hz_valid[starts // 16].astype(bool))
    out["hz0"][~out["hz0_valid"]] = 0
    return out


def sample(replay, segs, cfg, rng):
    c = cfg["learn"]["skill_batch"]
    W = c["T"] + c["burnin"]
    starts = [(schema, t) for schema, lo, hi, _ in segs for t in range((lo + 15) // 16 * 16, hi - W + 2, 16)]
    if not starts:
        return None
    selected = np.asarray(starts)[rng.choice(len(starts), c["B"])]
    out = windows(replay, selected[:, 1], W)
    out["cons_valid"] = out["t"][:, c["burnin"] :] % 9 != 0
    out["schema_id"] = np.broadcast_to(selected[:, :1], out["cons_valid"].shape).copy()
    return out


def anchor_steps(segs, cfg):
    c, out, count, seen = cfg["anchors"], [[], []], {}, set()
    for schema, lo, hi, inst in segs:
        for held, cap in enumerate((c["n"], c["holdout"])):
            limit = c["per_schema_max"] if not held else max(1, c["per_schema_max"] * c["holdout"] // c["n"])
            candidates = [t for t in range(lo, hi + 1) if (t % 9 == 0) == bool(held) and t not in seen]
            n = min(limit - count.get((schema, held), 0), len(candidates), cap - len(out[held]))
            if n <= 0:
                continue
            ticks = np.asarray(candidates)[np.linspace(0, len(candidates) - 1, n).round().astype(int)]
            out[held].extend((schema, int(t), inst) for t in ticks)
            seen.update(ticks)
            count[schema, held] = count.get((schema, held), 0) + n
        if len(out[0]) == c["n"] and len(out[1]) == c["holdout"]:
            break
    return out[0] + out[1]
