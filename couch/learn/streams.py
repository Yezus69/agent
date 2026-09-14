import numpy as np

from couch.assessor.psi_kappa import f_inputs
from couch.assessor.versions import phi_target
from couch.learn.rewards import since_entry
from couch.memory.ledger import KIND
from couch.teacher.guards import OUTCOME, SUCCESS


def choose(ids, B, rng, recent=None, frac=0.6):
    if not len(ids):
        return np.zeros(0, np.int64)
    recent = ids[:0] if recent is None else recent
    n = int(B * frac) if len(recent) else 0
    return np.concatenate([rng.choice(recent, n), rng.choice(ids, B - n)]).astype(np.int64)


def idm_pairs(replay, B, rng, holdout=False):
    n, m = len(replay), replay.m
    ids = np.arange(1, n)
    good = (m["pre_pca"][ids] == 0) & (m["pre_pca"][ids - 1] == 0) & (m["ambiguous"][ids] == 0)
    ids = ids[good & ((ids % 5 == 0) == holdout)]
    if not len(ids):
        return None
    ids = rng.choice(ids, min(B, len(ids)), replace=False) if holdout else rng.choice(ids, B)
    return dict(f0=m["F"][ids - 1], f1=m["F"][ids], a=m["a_exposure"][ids], t=ids)


def features(replay, ids, goal, snap):
    m, n = replay.m, len(replay)
    node = np.asarray(m["node_id"][:n])
    age = since_entry(node).astype(np.float32)
    recent = np.asarray(m["new_node"][:n], np.float32)
    recent = np.maximum.reduce([np.pad(recent[: n - i], (i, 0)) for i in range(min(10, n))])
    hops = np.full(np.shape(ids), -1, np.float32)
    if snap is not None and snap.known(goal["target_node"]):
        ok = snap.known(node[ids])
        hops[ok] = snap.dist_to(int(goal["target_node"]))[node[ids][ok]]
    return f_inputs(
        m["c"][ids].astype(np.float32),
        m["tgt_feat"][ids, 0].astype(np.float32),
        m["tfeats"][ids, 0],
        m["hud_vals"][ids],
        m["hud_val_mask"][ids],
        hops,
        recent[ids],
        age[ids],
    )


def labeled(replay, rows, snap, cfg, rng, holdout=False):
    ls, hz, m, n = cfg["learn"]["labeled_stream"], cfg["runtime"]["tick_hz"], replay.m, len(replay)
    cr, pr = rows("clip_labels"), rows("pair_labels")
    if cr is None:
        cr = ()
    w, width = ls["pre_ticks"], ls["pre_ticks"] + ls["clip_steps"]
    hold_period = max(2, round(1 / cfg["assessor"]["acc_pair_holdout_frac"]))

    def valid(lo, hi, inst):
        return (
            0 < inst < len(replay.goals)
            and replay.goals[inst]["valid"]
            and lo >= w
            and hi < n
            and hi > lo
            and not m["pre_pca"][lo - w + 1 : hi + 1].any()
        )

    canonical, paired = [], set()
    if pr is not None:
        for p in pr:
            if p["order"] == 0 and max(p["clip_a"], p["clip_b"]) < len(cr):
                a, b = int(p["clip_a"]), int(p["clip_b"])
                if all(valid(int(cr[i]["t_start"]), int(cr[i]["t_end"]), int(cr[i]["instance"])) for i in (a, b)):
                    canonical.append(p)
                    paired.update((a, b))
    single = [
        i for i, r in enumerate(cr) if r["kind"] == 1 and valid(int(r["t_start"]), int(r["t_end"]), int(r["instance"]))
    ]
    units = [(int(p["clip_a"]), int(p["clip_b"]), p) for p in canonical] + [(i, -1, None) for i in single]
    units = [u for u in units if ((int(cr[u[0]]["query_t"]) // hz % hold_period == 0) == holdout)]
    picked, pair_idx, preferred, pair_valid = [], [], [], []
    if units:
        end = np.array([cr[u[0]]["t_end"] for u in units])
        ids = (
            np.arange(min(len(units), 256))
            if holdout
            else choose(np.arange(len(units)), ls["B"], rng, np.flatnonzero(end > n - 600 * hz), ls["recent_frac"])
        )
        for j in ids:
            a, b, p = units[j]
            if len(picked) + (2 if b >= 0 else 1) > (512 if holdout else ls["B"]):
                continue
            base = len(picked)
            picked.append(a)
            if b >= 0:
                picked.append(b)
                pair_idx.append((base, base + 1))
                preferred.append(int(p["preferred"]))
                pair_valid.append(int(p["consistent"][0]))
    clips = None
    if picked:
        c = cr[np.array(picked)]
        f, val, pt, tracked = [], [], [], []
        for r in c:
            lo, hi, inst = int(r["t_start"]), int(r["t_end"]), int(r["instance"])
            ids = np.arange(lo - w + 1, hi + 1)[-width:]
            nf = len(ids)
            f.append(np.pad(features(replay, ids, replay.goals[inst], snap), ((0, width - nf), (0, 0))))
            val.append(np.arange(width) < nf)
            tf = m["tfeats"][ids, 0]
            mask = (m["tgt_mask"][ids, 0] > 0) & (tf[:, 3] == 0)
            pt.append(np.pad(phi_target(mask, tf[:, 0], tf[:, 1], tf[:, 2]), (0, width - nf)))
            tracked.append(np.pad(mask, (0, width - nf)))
        clips = dict(
            f=np.array(f),
            valid=np.array(val),
            goal_inputs=replay.goal_inputs(c["instance"]).astype(np.float32),
            end_state=c["end_state"],
            end_w=c["weight"] * (c["end_state"] >= 0),
            within=c["within"],
            camera_only=c["camera_only"],
            kind=c["kind"],
            weight=c["weight"].copy(),
            phi_target=np.array(pt, np.float32),
            bootstrap_mask=np.array(tracked),
            pair_idx=np.array(pair_idx, np.int64).reshape(-1, 2),
            preferred=np.array(preferred, np.int64),
            pair_valid=np.array(pair_valid, bool),
            ids=np.array(picked),
        )
    kp, ledger, attempts = [], rows("ledger"), rows("attempts")
    vr = rows("verify_labels")
    if vr is not None:
        kp += [(int(r["before_t"]), int(r["after_t"]), int(r["instance"]), int(r["answer"]), 0) for r in vr]
    if ledger is not None:
        for r in ledger:
            inst, t = int(r["instance"]), int(r["t"])
            if r["kind"] != KIND["completion"] or r["soft"] or not (0 < inst < len(replay.goals)):
                continue
            start = int(replay.goals[inst]["issued_t"])
            if r["success"] in (SUCCESS.index("counter"), SUCCESS.index("node_reached")):
                kp.append((start, t, inst, 1, 1))
            kp.append((start, t - 2 * hz, inst, 0, 2))
    if attempts is not None:
        for r in attempts:
            end = int(r["t_end"])
            if r["outcome"] == OUTCOME.index("timeout") and 0 <= end < n and m["psi"][end] > 0.7:
                kp.append((int(r["t_start"]), end, int(r["instance"]), 0, 3))
    for i in paired:
        r = cr[i]
        inst = int(r["instance"])
        if r["within"] == 0 and replay.goals[inst]["type"] == 0:
            kp.append((int(r["t_start"]), int(r["t_end"]), inst, 0, 4))
    instances = np.flatnonzero(replay.goals["valid"])
    for a, b in zip(instances[:-1], instances[1:], strict=True):
        kp.append((int(replay.goals[a]["issued_t"]), int(replay.goals[b]["issued_t"]), int(a), 0, 5))
    kp = list(dict.fromkeys(x for x in kp if valid(x[0], x[1], x[2]) and ((x[2] % hold_period == 0) == holdout)))
    pairs = None
    if kp:
        take = np.arange(len(kp)) if holdout else rng.choice(len(kp), ls["kappa_pairs"])
        if holdout and len(take) > 4096:
            take = rng.choice(take, 4096, replace=False)
        before, after, goals, dt, ans, source = [], [], [], [], [], []
        for i in take:
            lo, hi, inst, answer, kind = kp[i]
            g = replay.goals[inst]
            before.append(features(replay, np.arange(lo - w + 1, lo + 1), g, snap))
            after.append(features(replay, np.arange(hi - w + 1, hi + 1), g, snap))
            goals.append(g["encoder_inputs"].astype(np.float32))
            dt.append((hi - lo) / hz)
            ans.append(answer)
            source.append(kind)
        pairs = dict(
            f_before=np.array(before),
            f_after=np.array(after),
            goal_inputs=np.array(goals),
            dt=np.array(dt, np.float32),
            answer=np.array(ans),
            source=np.array(source),
            ids=np.array(take),
        )
    return (clips, pairs) if clips is not None or pairs is not None else None
