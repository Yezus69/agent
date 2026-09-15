import numpy as np
import torch

from couch.assessor.psi_kappa import f_inputs
from couch.assessor.versions import phi_target
from couch.learn.grounding import labels as ground_labels
from couch.memory.replay import CHUNK
from couch.memory.topomap import HOPS_CUR, HOPS_GOAL, NEAR_CUR, NEAR_GOAL, bfs
from couch.student.goal_encoder import FLAG
from couch.student.model import PERCEPTION
from couch.teacher.guards import FAMILY, OUTCOME, SOURCE

PLACE, TEXT, TEACHER, RESET = (
    FAMILY.index("place"),
    FAMILY.index("text"),
    SOURCE.index("teacher"),
    OUTCOME.index("reset"),
)
INTENT_TICKS, HUD_RECENT_FRAC, R_ROOT_S = 30, 0.6, 1800


def hits(t, ts):
    u, c = np.unique(ts, return_counts=True)
    i = np.minimum(np.searchsorted(u, t), max(len(u) - 1, 0))
    return np.where(u[i] == t, c[i], 0) if len(u) else np.zeros(np.shape(t), np.int64)


def grid(P, cfg):
    w, h = cfg["adapter"]["framebuffer"]
    R = int(round((P * h / w) ** 0.5))
    return R, P // R


def since_entry(node):
    i = np.arange(node.shape[-1])
    chg = np.concatenate([np.ones((*node.shape[:-1], 1), bool), node[..., 1:] != node[..., :-1]], -1)
    return i - np.maximum.accumulate(np.where(chg, i, 0), -1)


def psi_windows(win, g, hops, burnin, version, sel):
    B, W = win["t"].shape
    node, new = win["node_id"], win["new_node"].astype(np.float32)
    recent = np.stack([new[:, max(0, j - 9) : j + 1].max(1) for j in range(W)], 1)
    f = f_inputs(
        win["c"].astype(np.float32),
        win["tgt_feat"][:, :, 0].astype(np.float32),
        win["tfeats"][:, :, 0],
        win["hud_vals"],
        win["hud_val_mask"],
        hops,
        recent,
        since_entry(node).astype(np.float32),
    )
    idx = np.clip(np.arange(W - burnin)[:, None] + burnin - 7 + np.arange(8), 0, None)
    fw, gi = f[:, idx][sel], g["encoder_inputs"][sel].astype(np.float32)
    dev, out = next(version.net.parameters()).device, []
    for i in range(0, len(fw), 512):
        x, y = torch.as_tensor(fw[i : i + 512]).to(dev), torch.as_tensor(gi[i : i + 512]).to(dev)
        out.append(version.net.psi(x, y).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def next_potential(win, g, phi, snap, cfg, burnin, version, terminal):
    out = np.zeros_like(phi)
    out[:, :-1] = phi[:, 1:]
    inst = win["goal_instance_id"][:, burnin:]
    fw, gi, positions = [], [], []
    for b, j in zip(*np.nonzero((inst[:, :-1] != inst[:, 1:]) & ~terminal[:, :-1]), strict=True):
        row, end = g[b, j], burnin + j + 1
        if not row["valid"] or inst[b, j] == 0:
            out[b, j] = 0
            continue
        node, target = int(win["node_id"][b, end]), int(row["target_node"])
        h = snap.hops(node, target) if snap.known(node) and snap.known(target) else -1
        if row["family"] == PLACE:
            out[b, j] = np.exp(-h / cfg["potential"]["hop_scale"]) if h >= 0 else 0
            if h < 0:
                phi[b, inst[b] == inst[b, j]] = 0
                out[b, inst[b] == inst[b, j]] = 0
            continue
        if row["family"] != TEXT:
            out[b, j] = 0
            continue
        tpl = win["tgt_feat"][b, end - 1, 0]
        values, masks = endpoint_targets(win, b, end, cfg)
        tf, tracked = values[0], bool(masks[0])
        prior = phi_target(tracked and not tf[3], tf[0], tf[1], tf[2], cfg["potential"].get("area_weighted", False))
        weight = 1.0 if version is None else version.w
        out[b, j] = weight * prior
        if weight == 1:
            continue
        ids = np.maximum(np.arange(end - 7, end + 1), 0)
        tfeats, features = win["tfeats"][b, ids, 0].copy(), win["tgt_feat"][b, ids, 0].copy()
        tfeats[-1], features[-1] = tf, tpl
        nh = np.array(
            [snap.hops(int(i), target) if snap.known(i) and snap.known(target) else -1 for i in win["node_id"][b, ids]]
        )
        new = np.array([win["new_node"][b, max(0, i - 9) : i + 1].max() for i in ids])
        fw.append(
            f_inputs(
                win["c"][b, ids],
                features,
                tfeats,
                win["hud_vals"][b, ids],
                win["hud_val_mask"][b, ids],
                nh,
                new,
                since_entry(win["node_id"])[b, ids],
            )
        )
        gi.append(row["encoder_inputs"].astype(np.float32))
        positions.append((b, j))
    if fw:
        dev = next(version.net.parameters()).device
        with torch.no_grad():
            p = (
                version.net.psi(torch.as_tensor(np.stack(fw), device=dev), torch.as_tensor(np.stack(gi), device=dev))
                .float()
                .cpu()
                .numpy()
            )
        for (b, j), value in zip(positions, p, strict=True):
            out[b, j] += (1 - version.w) * value
    return out


def endpoint_targets(win, b, end, cfg):
    from couch.perception.tracker import Tracker

    tc, (R, C) = cfg["perception"]["tracker"], grid(win["F"].shape[2], cfg)
    values, masks = win["tfeats"][b, end - 1].copy(), win["tgt_mask"][b, end - 1].copy()
    rgb = tc.get("rgb", {}).get("enabled", False)
    if rgb:
        values[0], masks[0] = win["rgb_prior"][b, end], win["rgb_prior_active"][b, end]
    values[masks == 0] = 0
    for j in np.flatnonzero(masks):
        if rgb and j == 0:
            continue
        tpl = win["tgt_feat"][b, end - 1, j]
        start = max(0, end - max(tc["lost_ticks"], tc["changed_ticks"]) - 1)
        changed = np.flatnonzero(np.any(win["tgt_feat"][b, start:end, j] != tpl, axis=-1))
        if len(changed):
            start += changed[-1] + 1
        tr, initial = Tracker(tc, R, C), win["tfeats"][b, start, j]
        tr.set(0, tpl, initial[:2], 0, None)
        tr.lost[0], tr.low[0], tr.last_dir[0] = initial[3], initial[3] * tc["lost_ticks"], initial[4:]
        for k in range(start + 1, end + 1):
            _, out, _ = tr.update(win["F"][b, k], k)
        values[j] = out[0]
    return values, masks


def bootstrap_inputs(win, lab, rows, replay, snap, cfg):
    bi, hz = cfg["learn"]["burnin"], cfg["runtime"]["tick_hz"]
    ar, keep, nxt = np.arange(rows["keep"].shape[0])[:, None], rows["keep"], rows["nxt"]
    out = {k: lab[k][ar, nxt].copy() for k in ("node_desc", "nmask", "desc_goal", "goal_is_place")}
    for k, source in (
        ("node_feats", "planner_feats"),
        ("adj", "planner_adj"),
        ("desc_cur", "desc"),
        ("flags", "flags"),
    ):
        out[k] = win[source][ar, nxt + bi].copy()
    inst = win["goal_instance_id"][:, bi:]
    cut = rows["valid"] & rows["cont"].astype(bool) & (inst[ar, keep] != inst[ar, nxt])
    cuts = sorted((int(win["t"][b, bi + nxt[b, j]]), b, j) for b, j in zip(*np.nonzero(cut), strict=True))
    if snap is None:
        for key in ("node_desc", "node_feats", "adj", "nmask", "desc_goal", "goal_is_place"):
            out[key][:] = 0
    for _, b, j in cuts:
        end, old = bi + int(nxt[b, j]), bi + int(keep[b, j])
        iid = int(inst[b, keep[b, j]])
        valid = 0 < iid < len(replay.goals) and replay.goals[iid]["valid"]
        out["flags"][b, j] = win["flags"][b, old] if valid else 0
        f = out["flags"][b, j]
        f[FLAG["nocontrol"]], f[FLAG["lag"]] = win["nocontrol"][b, end], win["lag"][b, end]
        if not valid:
            out["desc_goal"][b, j], out["goal_is_place"][b, j] = 0, False
            continue
        goal = replay.goals[iid]
        tf, mask = endpoint_targets(win, b, end, cfg)
        f[8:16] = tf[0]
        f[FLAG["tracked"]], f[FLAG["hazards"]] = (
            (mask[:3] * (1 - tf[:3, 3])).sum() / 3,
            (mask[3:] * (1 - tf[3:, 3])).sum() / 3,
        )
        age = (~win["nocontrol"][b, old:end].astype(bool)).sum() / max(1, goal["ttl_s"] * hz)
        f[FLAG["age_over_ttl"]] = min(2, f[FLAG["age_over_ttl"]] + age)
    if not cuts or snap is None:
        return out
    m = {k: np.asarray(replay.m[k]) for k in ("t", "planner_ids", "planner_adj", "planner_feats", "node_id", "visits")}
    total = len(replay)
    seen, events = getattr(replay, "_planner_events", (0, np.zeros(0, np.int64)))
    for start in range(max(1, seen), total, CHUNK):
        end = min(total, start + CHUNK)
        changed = np.any(m["planner_ids"][start:end] != m["planner_ids"][start - 1 : end - 1], axis=1)
        changed |= np.any(m["planner_adj"][start:end] != m["planner_adj"][start - 1 : end - 1], axis=(1, 2))
        changed |= np.any(
            m["planner_feats"][start:end, :, 3:5] != m["planner_feats"][start - 1 : end - 1, :, 3:5], axis=(1, 2)
        )
        events = np.append(events, start + np.flatnonzero(changed))
    if seen == 0:
        events = np.insert(events, 0, 0)
    replay._planner_events = total, events
    n, adjacency, flags = snap.next_id, np.zeros((snap.next_id, snap.next_id), bool), np.zeros((snap.next_id, 2))
    event_pos = 0
    for tick, b, j in cuts:
        end = bi + int(nxt[b, j])
        stop = np.searchsorted(m["t"][events], tick, side="right")
        for off in range(event_pos, stop, 1024):
            ee = events[off : min(stop, off + 1024)]
            ids = m["planner_ids"][ee]
            valid = snap.known(ids)
            observed = valid[:, :, None] & valid[:, None, :]
            pairs = (ids[:, :, None] * n + ids[:, None, :])[observed]
            unique, latest = np.unique(pairs[::-1], return_index=True)
            adjacency.ravel()[unique] = m["planner_adj"][ee][observed][len(pairs) - 1 - latest]
            nodes = ids[valid]
            unique, latest = np.unique(nodes[::-1], return_index=True)
            flags[unique] = m["planner_feats"][ee, :, 3:5][valid][len(nodes) - 1 - latest]
        event_pos = stop
        cutoff, cur = int(win["t"][b, end - 1]), int(win["node_id"][b, end - 1])
        iid = int(inst[b, keep[b, j]])
        valid_goal = 0 < iid < len(replay.goals) and replay.goals[iid]["valid"]
        target = int(replay.goals[iid]["target_node"]) if valid_goal else -1
        alive = snap.known(np.arange(n)) & (snap.created_t <= cutoff)
        adj = adjacency & alive[:, None] & alive[None]
        dc = bfs(lambda i, adj=adj: np.flatnonzero(adj[i]), cur, n)
        dg = bfs(lambda i, adj=adj: np.flatnonzero(adj[:, i]), target if 0 <= target < n and alive[target] else -1, n)
        stop = int(np.searchsorted(m["t"][:total], cutoff, side="right"))
        nodes = m["node_id"][:stop]
        valid = np.flatnonzero((nodes >= 0) & (nodes < n))
        last = np.full(n, -1, np.int64)
        np.maximum.at(last, nodes[valid], valid)
        visits = np.where(last >= 0, m["visits"][np.maximum(last, 0)], 0)
        ids = sorted(np.flatnonzero(alive & (dc >= 0) & (dc <= HOPS_CUR)), key=lambda i: (dc[i], -last[i], i))[
            :NEAR_CUR
        ]
        rest = set(np.flatnonzero(alive & (dg >= 0) & (dg <= HOPS_GOAL))) - set(ids)
        ids += sorted(rest, key=lambda i: (dg[i], -last[i], i))[:NEAR_GOAL]
        ids = np.asarray(ids, np.int64)
        for key in ("node_desc", "node_feats", "adj", "nmask"):
            out[key][b, j] = 0
        out["node_desc"][b, j, : len(ids)] = snap.desc(ids, 0)
        out["nmask"][b, j, : len(ids)] = 1
        out["adj"][b, j, : len(ids), : len(ids)] = adj[np.ix_(ids, ids)]
        cols = [
            np.log1p(visits[ids]),
            np.where(dc[ids] >= 0, dc[ids] / 10, -1),
            np.where(dg[ids] >= 0, dg[ids] / 10, -1),
        ]
        age = np.log1p((tick - snap.created_t[ids]) / hz) / 10
        out["node_feats"][b, j, : len(ids)] = np.column_stack([*cols, flags[ids], age])
        out["desc_goal"][b, j] = snap.desc(target, 0)
        out["goal_is_place"][b, j] = bool(valid_goal and replay.goals[iid]["family"] == PLACE and snap.known(target))
    return out


def labels(
    win,
    snap,
    cfg,
    burnin=None,
    ledger=None,
    goals=None,
    attempts_rows=None,
    contracts_rows=None,
    version=None,
    ground_cache=None,
    life_unknown=(),
):
    burnin = cfg["learn"]["burnin"] if burnin is None else burnin
    hz, B, W = cfg["runtime"]["tick_hz"], *win["F"].shape[:2]
    n = W - burnin
    ids, node, view = (win[k][:, burnin:] for k in ("planner_ids", "node_id", "view_idx"))

    def z(*s, d=np.float32):
        return np.zeros((B, n, *s), d)

    known = snap.known if snap else (lambda i: np.zeros(np.shape(i), bool))
    lab = {k: z(d=np.uint8) for k in ("completion", "completion_paid", "life_lost", "reset")}
    lab["life_valid"] = ~np.isin(win["t"][:, burnin:], life_unknown)
    lab.update(r_root=z(), phi=z(), phi_next=z(), mask=np.maximum(win["lag"], win["nocontrol"])[:, burnin:])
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
    resets = [r["t"] for r in ledger.events("reset")] if ledger is not None else ()
    lab.update(
        ground_labels(win, contracts_rows, cfg, burnin, resets, ground_cache),
        tnode_target=z(256),
        tnode_valid=z(d=bool),
    )
    lab.update(e_g_next=z(256), intent_valid=z(d=bool), type=z(d=np.int64), succ=z(d=np.int64), elem=z(d=np.int64))
    lab.update(k=z(), k_valid=z(d=bool), contract_valid=z(d=bool))
    if ledger is None and goals is None:
        return lab
    tt, inst = (win[k][:, burnin:].astype(np.int64) for k in ("t", "goal_instance_id"))
    lab["ledger_flags"] = win["ledger_flags"][:, burnin:].astype(np.float32)
    if ledger is not None:
        comp = ledger.events("completion")
        ct = np.array([(r["t"] << 32) + r["instance"] for r in comp], np.int64)
        verified = np.array([not r["soft"] for r in comp], bool)
        paid = verified & np.array([r["paid"] for r in comp], bool)
        key = (tt << 32) + inst
        lab["completion"], lab["completion_paid"] = np.isin(key, ct[verified]), np.isin(key, ct[paid])
        ll, now = ledger.events("life_lost"), max(tt.max(), max((r["t"] for r in ledger.rows), default=0))
        mature = cfg["perception"]["life_lost"]["provisional_confirm_s"] * hz
        lab["life_lost"] = np.isin(tt, [r["t"] for r in ll if not r["provisional"] or now - r["t"] >= mature])
        lab["reset"] = np.isin(tt, [r["t"] for r in ledger.events("reset")])
        lab["life_valid"] |= lab["reset"].astype(bool)
        lab["r_root"] = hits(tt, [r["t"] for r in ledger.events("root_event")]).astype(np.float32)
        li, lm = ledger.tokens_batch(tt.ravel())
        lab["ledger_in"], lab["ledger_mask"] = li.reshape(B, n, 8, 520), lm.reshape(B, n, 8)
    if goals is None or snap is None:
        return lab
    g = goals[win["goal_instance_id"]]
    valid = (g["valid"] > 0) & (win["goal_instance_id"] > 0)
    tnode = np.where(valid & known(g["target_node"]), g["target_node"], -1)
    hops = np.full((B, W), -1, np.int64)
    dist = {int(i): snap.dist_to(int(i)) for i in np.unique(tnode[tnode >= 0])}
    for i, d in dist.items():
        m = (tnode == i) & known(win["node_id"])
        hops[m] = d[win["node_id"][m]]
    g, valid, tnode, hops = g[:, burnin:], valid[:, burnin:], tnode[:, burnin:], hops[:, burnin:]
    is_place, is_text = valid & (g["family"] == PLACE), valid & (g["family"] == TEXT)
    lab["goal_is_place"], lab["desc_goal"] = is_place, snap.desc(tnode, 0).astype(np.float32)
    lab["tnode_target"], lab["tnode_valid"] = lab["desc_goal"], tnode >= 0
    phi = np.where(is_place & (hops >= 0), np.exp(-hops / cfg["potential"]["hop_scale"]), 0.0)
    for b in range(B):
        seg, _ = segments(inst[b], *(lab[k][b] for k in ("completion", "life_lost", "reset")))
        bad = np.unique(seg[is_place[b] & (hops[b] < 0)])
        phi[b][np.isin(seg, bad)] = 0
    tf, tracked = win["tfeats"][:, burnin:, 0], win["tgt_mask"][:, burnin:, 0].astype(np.float32)
    tracked *= 1 - tf[:, :, 3]
    pt = phi_target(tracked, tf[:, :, 0], tf[:, :, 1], tf[:, :, 2], cfg["potential"].get("area_weighted", False))
    w = 1.0 if version is None else version.w
    phi[is_text] = w * pt[is_text]
    if w < 1.0 and is_text.any():
        hops_full = np.full((B, W), -1, np.int64)
        hops_full[:, burnin:] = hops
        phi[is_text] += (1 - w) * psi_windows(win, g, hops_full, burnin, version, is_text)
    terminal = lab["completion"] | lab["life_lost"] | lab["reset"]
    lab["phi_next"] = next_potential(win, g, phi, snap, cfg, burnin, version, terminal).astype(np.float32)
    lab["phi"] = phi.astype(np.float32)
    lab["dijkstra_dist"] = np.where(hops >= 0, hops, 0).astype(np.float32)
    for b, t in zip(*np.nonzero(is_place & (hops > 0)), strict=True):
        d, s = dist[int(tnode[b, t])], int(node[b, t])
        nxt = min(x for x in snap.fwd[s] if d[x] == d[s] - 1)
        pos = np.flatnonzero(ids[b, t] == nxt)
        if len(pos):
            lab["dijkstra_next"][b, t], lab["plan_valid"][b, t] = pos[0], True
    lo, hi = int(tt.min()), int(tt.max())
    ar = attempts_rows[attempts_rows["source"] == TEACHER] if attempts_rows is not None else ()
    if len(ar):
        order = np.argsort(ar["instance"], kind="stable")
        pos = order[np.minimum(np.searchsorted(ar["instance"][order], inst), len(ar) - 1)]
        m = (ar["instance"][pos] == inst) & (inst > 0)
        r = ar[pos[m]]
        lab["type"][m], lab["succ"][m], lab["elem"][m] = r["type"], r["success"], np.where(r["elem"] < 0, 8, r["elem"])
        lab["k"][m], lab["k_valid"][m], lab["contract_valid"][m] = r["k"], r["k"] > 0, True
        for r in ar[(ar["t_start"] > lo) & (ar["t_start"] - INTENT_TICKS <= hi)]:
            m = (tt >= r["t_start"] - INTENT_TICKS) & (tt < r["t_start"])
            lab["e_g_next"][m], lab["intent_valid"][m] = r["e_g"], True
    return lab


def hud_batch(crops_rows, labels_rows, elements, B, rng, now, recent_ticks):
    if crops_rows is None or labels_rows is None or not len(crops_rows) or not len(labels_rows):
        return None
    tagged = ["schema_t" in rows.dtype.names for rows in (crops_rows, labels_rows)]
    if tagged[0] != tagged[1]:
        return None
    keys = ("t", "schema_t") if tagged[0] else ("t",)
    ct, lt = (np.rec.fromarrays([rows[k] for k in keys], names=keys) for rows in (crops_rows, labels_rows))
    ts, ci = np.unique(ct, return_index=True)
    V, M = np.zeros((len(ts), 8), np.float32), np.zeros((len(ts), 8), bool)
    pos = np.searchsorted(ts, lt)
    pos = np.minimum(pos, len(ts) - 1)
    hit = ts[pos] == lt
    for s in range(8):
        m = hit & (labels_rows["mask"][:, s] > 0)
        p, v = pos[m][::-1], labels_rows["vals"][m, s][::-1]
        u, first = np.unique(p, return_index=True)
        V[u, s], M[u, s] = v[first], True
    M &= crops_rows["mask"][ci] > 0
    ok = np.flatnonzero(M.any(1))
    if not len(ok):
        return None
    rec = ok[ts["t"][ok] >= now - recent_ticks]
    nr = int(round(B * HUD_RECENT_FRAC)) if len(rec) else 0
    j = np.concatenate([rng.choice(rec, nr), rng.choice(ok, B - nr)])
    bar = np.zeros((B, 8), bool)
    if tagged[0]:
        bar = crops_rows["is_bar"][ci[j]].astype(bool)
    else:
        bar[:, : len(elements)] = [e.get("type") == "bar" for e in elements[:8]]
    crops = crops_rows["crops"][ci[j]].transpose(0, 1, 4, 2, 3)
    return dict(crops=np.ascontiguousarray(crops), vals=V[j], val_mask=M[j], is_bar=bar)


def clean(replay, t_end, burnin):
    return t_end >= burnin - 1 and t_end < len(replay) and not replay.m["pre_pca"][t_end - burnin + 1 : t_end + 1].any()


def window(replay, t_end, burnin):
    t_end = np.asarray(t_end)
    idx = t_end[..., None] + np.arange(1 - burnin, 1)
    d = {k: replay.m[k][idx] for k in PERCEPTION + ("a", "t")}
    return dict(d, hz0=np.zeros(t_end.shape + replay.hz.shape[1:], replay.hz.dtype))


def attempt_batch(rows, replay, ledger, snap, cfg, rng, now):
    if rows is None or snap is None or not len(rows):
        return None
    lc, hz, burnin = cfg["learn"]["attempt_batch"], cfg["runtime"]["tick_hz"], cfg["learn"]["burnin"]
    by_inst = {int(r["instance"]): i for i, r in enumerate(rows)}
    succ = np.array([by_inst.get(int(s), -1) for s in rows["successor"]])
    ok = np.flatnonzero((rows["t_end"] >= 0) & (succ >= 0) & (rows["t_end"][np.maximum(succ, 0)] >= 0))
    ok = np.array(
        [
            i
            for i in ok
            if rows["instance"][i] % 5 and all(clean(replay, int(rows[k][i]), burnin) for k in ("t_start", "t_end"))
        ],
        np.int64,
    )
    if not len(ok):
        return None
    B = lc["B"]
    rec = ok[rows["t_end"][ok] >= now - 3600 * hz]
    nr = int(round(B * lc["recent_frac"])) if len(rec) else 0
    j = np.concatenate([rng.choice(rec, nr), rng.choice(ok, B - nr)])
    r, s = rows[j], rows[succ[j]]
    at = {k: window(replay, r[f"t_{k}"], burnin) for k in ("start", "end")}
    for k, t in (("start", r["t_start"]), ("end", r["t_end"])):
        at[f"ledger_in_{k}"], at[f"ledger_mask_{k}"] = ledger.tokens_batch(t)
        at[f"ledger_flags_{k}"] = r[f"ledger_flags_{k}"]
        at[f"desc_node_{k}"] = snap.desc(r[f"node_{k}"], 0).astype(np.float32)
    keep = np.isclose(s["cands"].astype(np.float32), r["encoder_inputs"].astype(np.float32)[:, None]).all(-1)
    at.update(goal=r["encoder_inputs"], cands=s["cands"], cand_mask=(s["cand_mask"] > 0) & ~keep)
    rt = np.array([e["t"] for e in ledger.events("root_event")], np.int64)
    dt = (rt[None] - r["t_start"][:, None]) / (hz * R_ROOT_S)
    inside = (rt[None] >= r["t_start"][:, None]) & (rt[None] <= r["t_end"][:, None])
    at["R_root"] = (np.exp(-dt) * inside).sum(1).astype(np.float32)
    at["tau"] = ((r["t_end"] - r["t_start"]) / hz).astype(np.float32)
    at.update(c=(r["outcome"] != RESET).astype(np.float32), outcome=r["outcome"].astype(np.int64))
    return at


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
    keep = np.flatnonzero(mask == 0)
    r = np.asarray(r_L, np.float64)[keep].copy()
    disc = np.ones(len(keep))
    starts = np.r_[0, 1 + np.flatnonzero(seg_id[1:] != seg_id[:-1])]
    for start, end in zip(starts, np.r_[starts[1:], len(r_L)], strict=True):
        positions = np.flatnonzero((keep >= start) & (keep < end))
        if not len(positions):
            continue
        first = positions[0]
        r[first] += sum(gamma ** (t - start) * r_L[t] for t in range(start, keep[first]))
        for j in positions:
            stop = keep[j + 1] if j < positions[-1] else end
            r[j] += sum(gamma ** (t - keep[j]) * r_L[t] for t in range(keep[j] + 1, stop))
            disc[j] = gamma ** (stop - keep[j])
    return r, disc, keep
