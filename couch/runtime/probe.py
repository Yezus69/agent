import numpy as np

from couch.adapter.base import STICK


def neutral(action_spec):
    slots = [[STICK["center"]] if kind == "grid" else [0] * n for _, kind, n in action_spec.factors]
    return np.concatenate(slots).astype(np.int16)


def controls(action_spec):
    base, slots, grids, i = neutral(action_spec), [], [], 0
    for _, kind, n in action_spec.factors:
        if kind == "grid":
            grids.append(i)
        else:
            slots += [(i + j, 2) for j in range(n)]
        i += 1 if kind == "grid" else n
    slots += [(g, cell) for g in grids for cell in STICK.values() if cell != STICK["center"]]
    out = []
    for k, v in slots:
        a = base.copy()
        a[k] = v
        out.append(a)
    return out


def schedule(action_spec, cfg_probe, tick_hz, rng):
    ctl, base = controls(action_spec), neutral(action_spec)
    hold, rel = cfg_probe["hold_ms"] * tick_hz // 1000, cfg_probe["release_ms"] * tick_hz // 1000
    slot = np.array([int(np.flatnonzero(c != base)[0]) for c in ctl])
    rows = [a for c in ctl for a in [c] * hold + [base] * rel]
    n = cfg_probe["random_s"] * tick_hz // (hold + rel)
    while n:
        i, j = rng.choice(len(ctl), 2, replace=False)
        if slot[i] != slot[j]:
            rows += [np.where(ctl[i] != base, ctl[i], ctl[j])] * hold + [base] * rel
            n -= 1
    return np.stack(rows)


def confirm_taps(rows, action_spec, after, confirm, rel):
    names, slot = {}, 0
    for f, kind, n in action_spec.factors:
        if kind != "grid":
            names.update({name: slot + j for j, name in enumerate(action_spec.names[f])})
        slot += 1 if kind == "grid" else n
    held = (rows[:, [names[n] for n in after]] == 2).any(1)
    rows[np.flatnonzero(held[:-1] & ~held[1:]) + rel, names[confirm]] = 1
    return rows


def coldstart(action_spec, cfg_probe, tick_hz, rng, fixup=None):
    s = schedule(action_spec, cfg_probe, tick_hz, rng)
    gap = np.tile(neutral(action_spec), (cfg_probe["repeat_at_s"] * tick_hz - len(s), 1))
    out = np.concatenate([s, gap, s])
    if fixup:
        out = confirm_taps(
            out, action_spec, fixup["after"], fixup["confirm"], cfg_probe["release_ms"] * tick_hz // 1000
        )
    return out
