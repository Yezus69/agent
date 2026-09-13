import numpy as np


def p_intent(e_g_hat, e_gs, temp):
    if e_g_hat is None:
        return np.zeros(len(e_gs), np.float32)
    x = np.asarray(e_gs, np.float32) @ np.asarray(e_g_hat, np.float32) / temp
    p = np.exp(x - x.max())
    return p / p.sum()


def scores(q_h, p_succ, prior, p_int, rank, births_per_min, shelved, keep, recover, lam_prior, lam_self, S_H, cfg):
    q_h, p_succ = np.asarray(q_h, np.float64), np.asarray(p_succ, np.float64)
    qn = (q_h - np.median(q_h)) / max(1.0, S_H)
    bf = float(np.clip(births_per_min / cfg["births_factor_div"], 0, 1))
    return (
        qn
        + lam_prior * np.asarray(prior, np.float64)
        + lam_self * np.asarray(p_int, np.float64)
        + cfg["lambda_front"] * np.asarray(rank, np.float64) * bf
        + cfg["succ_weight"] * np.log(p_succ + 0.05)
        - cfg["shelved_penalty"] * np.asarray(shelved, np.float64)
        + cfg["keep_bonus"] * np.asarray(keep, np.float64)
        + cfg["recover_score"] * np.asarray(recover, np.float64)
    )


def pick(s, keep_idx, recover_idx, at_boundary, age_s, rng, cfg):
    s = np.asarray(s, np.float64)
    if recover_idx >= 0:
        return recover_idx
    others = np.flatnonzero(np.arange(len(s)) != keep_idx)
    if not len(others):
        return None
    if at_boundary:
        if rng.random() < cfg["epsilon_top3_at_boundaries"]:
            return int(rng.choice(others[np.argsort(-s[others])[:3]]))
        return int(others[s[others].argmax()])
    b = int(others[s[others].argmax()])
    if keep_idx < 0:
        return b
    if s[b] > s[keep_idx] + cfg["switch_hysteresis"] and age_s > cfg["min_age_before_switch_s"]:
        return b
    return None
