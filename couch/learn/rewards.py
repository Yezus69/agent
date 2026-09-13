import numpy as np


def labels(win, snap, cfg, burnin=None):
    burnin = cfg["learn"]["burnin"] if burnin is None else burnin
    B, n, P = win["F"].shape[0], win["F"].shape[1] - burnin, win["F"].shape[2]
    ids, node, view = (win[k][:, burnin:] for k in ("planner_ids", "node_id", "view_idx"))

    def z(*s, d=np.float32):
        return np.zeros((B, n, *s), d)

    known = snap.known if snap else (lambda i: np.zeros(np.shape(i), bool))
    lab = {k: z(d=np.uint8) for k in ("completion", "life_lost", "reset")}
    lab.update(r_root=z(), phi=z(), mask=np.maximum(win["lag"], win["nocontrol"])[:, burnin:])
    lab["node_desc"] = snap.desc(ids, 0) if snap else z(32, 256, d=np.float16)
    lab["nmask"] = ((ids >= 0) & known(ids)).astype(np.uint8)
    lab.update(desc_goal=z(256), goal_is_place=z(d=bool), ledger_in=z(8, 520, d=np.float16))
    lab.update(ledger_mask=z(8, d=np.uint8), ledger_flags=z(16))
    lab["loc_target"] = snap.desc(node, np.maximum(view, 0)) if snap else z(256, d=np.float16)
    ok = np.asarray(known(node) & (view >= 0))
    if snap:
        ok[ok] = view[ok] < snap.view_count[node[ok]]
    lab["loc_valid"] = ok
    lab.update(dijkstra_next=z(d=np.int64), dijkstra_dist=z(), plan_valid=z(d=bool))
    lab.update(patch_target=z(P), visible=z(), ground_valid=z(d=bool), tnode_target=z(256), tnode_valid=z(d=bool))
    lab.update(e_g_next=z(256), intent_valid=z(d=bool), type=z(d=np.int64), succ=z(d=np.int64), elem=z(d=np.int64))
    lab.update(k=z(), k_valid=z(d=bool), contract_valid=z(d=bool))
    return lab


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
