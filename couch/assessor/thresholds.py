import numpy as np


def tau_from_fpr(p_yes_neg, p_yes_pos, fpr_target=0.05, min_neg=100, min_recall=0.5):
    neg, pos = np.sort(np.asarray(p_yes_neg, np.float64)), np.sort(np.asarray(p_yes_pos, np.float64))
    if len(neg) < min_neg or len(pos) == 0:
        return None
    cands = np.unique(np.concatenate([[0.0], neg, pos, np.nextafter(neg.astype(np.float32), np.float32(np.inf))]))
    n_fp = len(neg) - np.searchsorted(neg, cands, "left")
    ok = np.flatnonzero(n_fp <= np.floor(fpr_target * len(neg) + 1e-9))
    if len(ok) == 0:
        return None
    tau = cands[ok[0]]
    return float(tau) if len(pos) - np.searchsorted(pos, tau, "left") >= min_recall * len(pos) else None
