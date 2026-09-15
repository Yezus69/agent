import numpy as np

from couch.memory.replay import LEDGER_KIND, SCRIPTED_SOURCE
from couch.memory.skills import windows


def episodes(replay, clips, ledger, cfg, holdout=False, within=1):
    if clips is None:
        return []
    m, n = replay.m, len(replay)
    period = max(2, round(1 / cfg["assessor"]["acc_pair_holdout_frac"]))
    unsafe = np.zeros(0, np.int64)
    if ledger is not None:
        kinds = [LEDGER_KIND.index(k) for k in ("reset", "life_lost")]
        unsafe = ledger["t"][np.isin(ledger["kind"], kinds)]
    result, seen = [], set()
    for ordinal, row in enumerate(clips[clips["kind"] == 2]):
        lo, hi, inst = (int(row[k]) for k in ("t_start", "t_end", "instance"))
        identity = lo, hi, inst
        if identity in seen:
            continue
        seen.add(identity)
        if ((ordinal + 1) % period == 0) != holdout:
            continue
        if row["within"] != within or row["damage"] != 0 or row["weight"] <= 0:
            continue
        if not (0 <= lo < hi < n and 0 < inst < len(replay.goals) and replay.goals[inst]["valid"]):
            continue
        if row["query_t"] < hi or hi - lo > cfg["learn"]["bc"].get("motor_max_ticks", 100):
            continue
        if np.any((unsafe >= lo) & (unsafe <= hi)) or m["pre_pca"][lo : hi + 1].any():
            continue
        if not (m["goal_instance_id"][lo : hi + 1] == inst).all():
            continue
        if any(m[key][lo : hi + 1].any() for key in ("lag", "nocontrol")):
            continue
        if m["ambiguous"][lo + 1 : hi + 1].any():
            continue
        if not np.array_equal(m["a"][lo:hi], m["a_exposure"][lo + 1 : hi + 1]):
            continue
        source = m["scripted_source"][lo:hi]
        authority = m["override_mask"][lo:hi].astype(bool)
        scripted = np.isin(source, [SCRIPTED_SOURCE.index("macro"), SCRIPTED_SOURCE.index("mixed")]).all()
        student = (source == SCRIPTED_SOURCE.index("none")).all() and not authority.any()
        student = student and "motor_trial" in m and m["motor_trial"][lo:hi].astype(bool).all()
        if not ((scripted and authority.any(-1).all()) or student):
            continue
        result.append(identity)
    return result


def priors(replay, clips, ledger, cfg, holdout=False):
    if clips is None:
        return []
    period = max(2, round(1 / cfg["assessor"]["acc_pair_holdout_frac"]))
    blocked = []
    for ordinal, row in enumerate(clips[clips["kind"] == 2]):
        if row["within"] == -1 or row["damage"] != 0 or not holdout and (ordinal + 1) % period == 0:
            blocked.append((int(row["t_start"]), int(row["t_end"])))
    candidates = episodes(replay, clips, ledger, cfg, holdout, 0)
    candidates += episodes(replay, clips, ledger, cfg, holdout, -2)
    return [
        (lo, hi, inst)
        for lo, hi, inst in candidates
        if (replay.m["scripted_source"][lo:hi] == SCRIPTED_SOURCE.index("macro")).all()
        and not any(start < hi and end > lo for start, end in blocked)
    ]


def labels(win, episodes, burnin):
    ticks = win["t"][:, burnin:]
    inst = win["goal_instance_id"][:, burnin:]
    out = np.zeros(ticks.shape, bool)
    for lo, hi, goal in episodes:
        out |= (ticks >= lo) & (ticks < hi) & (inst == goal)
    return out


def mix(win, replay, episodes, cfg, rng):
    lc, n = cfg["learn"], len(replay)
    W = lc["burnin"] + lc["T"] + lc["T_extra"]
    cutoff = n - int(lc["holdout_recent_min"] * 60 * cfg["runtime"]["tick_hz"])
    starts = set()
    for lo, hi, _ in episodes:
        first = max(0, lo - lc["burnin"] - lc["T"] + 1)
        last = min(hi - lc["burnin"] - 1, cutoff - W)
        for start in range((first + 15) // 16 * 16, last + 1, 16):
            if not replay.m["pre_pca"][start : start + W].any():
                starts.add(start)
    count = min(lc["B"], round(lc["B"] * lc["bc"].get("motor_sample_fraction", 0.5)))
    if starts and count:
        sampled = windows(replay, rng.choice(sorted(starts), count), W)
        for key in win:
            win[key][:count] = sampled[key]
    return win
