import numpy as np

from couch.memory.ledger import KIND
from couch.teacher.guards import OUTCOME, SUCCESS


def completion_pairs(replay, rows, hz, window, hold_period, holdout):
    goals, m, n = replay.goals, replay.m, len(replay)
    observed, completed, negatives = {}, {}, []

    def record(lo, hi, inst, answer, source):
        key = (int(lo), int(hi), int(inst))
        previous = observed.setdefault(key, (int(answer), source))
        if previous is not None and previous[0] != answer:
            observed[key] = None
        if answer == 1:
            completed[inst] = min(hi, completed.get(inst, hi))

    vr, ledger, attempts, clips = (rows(k) for k in ("verify_labels", "ledger", "attempts", "clip_labels"))
    for r in () if vr is None else vr:
        record(r["before_t"], r["after_t"], r["instance"], r["answer"], 0)
    for r in () if ledger is None else ledger:
        inst, t = int(r["instance"]), int(r["t"])
        if r["kind"] != KIND["completion"] or r["soft"] or not (0 < inst < len(goals)):
            continue
        start = int(goals[inst]["issued_t"])
        completed[inst] = min(t, completed.get(inst, t))
        if r["success"] in (SUCCESS.index("counter"), SUCCESS.index("node_reached")):
            record(start, t, inst, 1, 1)
        negatives.append((start, t - 2 * hz, inst, 2))
    for r in () if attempts is None else attempts:
        end = int(r["t_end"])
        if r["outcome"] == OUTCOME.index("timeout") and 0 <= end < n and m["psi"][end] > 0.7:
            negatives.append((int(r["t_start"]), end, int(r["instance"]), 3))
    for r in () if clips is None else clips:
        inst = int(r["instance"])
        if r["within"] == 0 and 0 < inst < len(goals) and goals[inst]["type"] == 0:
            negatives.append((int(r["t_start"]), int(r["t_end"]), inst, 4))
    instances = np.flatnonzero(goals["valid"] & ((np.arange(len(goals)) % hold_period == 0) == holdout))
    owners = m["goal_instance_id"][:n]
    starts = np.r_[0, np.flatnonzero(owners[1:] != owners[:-1]) + 1]
    starts = starts[np.diff(np.r_[starts, n]) >= window]
    ids, first = np.unique(owners[starts], return_index=True)
    donors = dict(zip(ids, starts[first] + window - 1, strict=True))
    for a, b in zip(instances[:-1], instances[1:], strict=True):
        if b in donors:
            negatives.append((int(goals[a]["issued_t"]), int(donors[b]), int(a), 5))
    pairs = {k: v for k, v in observed.items() if v is not None}
    for lo, hi, inst, source in negatives:
        key = (lo, hi, inst)
        if key not in observed and hi < completed.get(inst, np.inf):
            pairs.setdefault(key, (0, source))
    return [(*key, *value) for key, value in pairs.items() if ((key[2] % hold_period == 0) == holdout)]
