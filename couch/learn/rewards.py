import numpy as np


def segments(instance_id, completion, life_lost, reset):
    kind = np.where(reset > 0, 3, np.where(life_lost > 0, 2, np.where(completion > 0, 1, 0)))
    new = np.ones(len(instance_id), bool)
    new[1:] = (instance_id[1:] != instance_id[:-1]) | (kind[:-1] != 0)
    return np.cumsum(new) - 1, kind


def shaping(phi, gamma, terminal_kind):
    phi = np.asarray(phi, np.float64)
    return gamma * phi[1:] * (terminal_kind == 0) - phi[:-1]


def compose(completion, F, r_root, life_lost, w_completion=1.0, w_root=5.0, w_death=0.5):
    return w_completion * completion + F + w_root * r_root - w_death * life_lost


def carry_forward(r_L, mask, seg_id, gamma):
    T = len(r_L)
    keep = np.flatnonzero(mask == 0)
    r = np.asarray(r_L, np.float64)[keep].copy()
    disc = np.ones(len(keep))
    for n, i in enumerate(keep):
        end = i + 1
        while end < T and seg_id[end] == seg_id[i] and (n + 1 == len(keep) or end < keep[n + 1]):
            end += 1
        disc[n] = gamma ** (end - i)
        if end == T or seg_id[end] != seg_id[i]:
            r[n] += sum(gamma ** (m - i) * r_L[m] for m in range(i + 1, end))
    start = None
    for t in range(T):
        if mask[t] and (start is None or seg_id[t] != seg_id[start]):
            start = t
        if mask[t] == 0 and start is not None:
            if seg_id[t] == seg_id[start]:
                r[np.searchsorted(keep, t)] += sum(gamma ** (m - start) * r_L[m] for m in range(start, t))
            start = None
    return r, disc, keep
