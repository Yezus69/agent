import numpy as np
import torch

from couch.assessor.psi_kappa import f_inputs
from couch.learn.rewards import segments, since_entry
from couch.manager.candidates import place_e_g
from couch.memory.replay import CHUNK
from couch.memory.topomap import bfs
from couch.student.goal_encoder import encode_inputs, pack_flags
from couch.teacher.guards import FAMILY, SOURCE, SUCCESS, TYPE


def historical_edges(replay, snap, ticks):
    m, total = {k: np.asarray(replay.m[k]) for k in ("t", "planner_ids", "planner_adj")}, len(replay)
    seen, events = getattr(replay, "_her_planner_events", (0, np.zeros(0, np.int64)))
    additions = [events] if seen else [np.array([0], np.int64)]
    for start in range(max(1, seen), total, CHUNK):
        end = min(total, start + CHUNK)
        changed = np.any(m["planner_ids"][start:end] != m["planner_ids"][start - 1 : end - 1], axis=1)
        changed |= np.any(m["planner_adj"][start:end] != m["planner_adj"][start - 1 : end - 1], axis=(1, 2))
        additions.append(start + np.flatnonzero(changed))
    events = np.concatenate(additions)
    replay._her_planner_events = total, events
    ticks = np.unique(ticks)
    positions = np.searchsorted(m["t"][events], ticks, side="right") - 1
    out = {int(t): np.zeros(len(snap.edge_ab), bool) for t in ticks[positions < 0]}
    count = max(0, int(positions.max(initial=-1)) + 1)
    step = max(1, (1 << 20) // max(1, snap.next_id + 6 * len(snap.edge_ab)))
    state = np.zeros(len(snap.edge_ab), bool)
    for start in range(0, count, step):
        end = min(count, start + step)
        ids = m["planner_ids"][events[start:end]]
        position = np.full((len(ids), snap.next_id), -1)
        rows, columns = np.nonzero(snap.known(ids))
        position[rows, ids[rows, columns]] = columns
        a, b = position[:, snap.edge_ab].transpose(2, 0, 1)
        observed = (a >= 0) & (b >= 0)
        values = m["planner_adj"][events[start:end, None], a, b].astype(bool)
        last = np.maximum.accumulate(np.where(observed, np.arange(len(ids))[:, None], -1), axis=0)
        states = np.where(last >= 0, values[last, np.arange(len(state))[None]], state[None])
        selected = (positions >= start) & (positions < end)
        out.update(
            (int(t), states[p - start].copy()) for t, p in zip(ticks[selected], positions[selected], strict=True)
        )
        state = states[-1]
    return out


def neighborhood(snap, cur, goal, t, cfg, edge_trav=None):
    pc, hz, n = cfg["student"]["planner"], cfg["runtime"]["tick_hz"], snap.next_id
    alive = snap.known(np.arange(n)) & (snap.created_t <= t)
    fwd, rev = {}, {}
    for (a, b), first, traversable in zip(
        snap.edge_ab, snap.edge_first_t, snap.edge_trav if edge_trav is None else edge_trav, strict=True
    ):
        if traversable and first <= t and alive[a] and alive[b]:
            fwd.setdefault(int(a), []).append(int(b))
            rev.setdefault(int(b), []).append(int(a))
    cur = cur if 0 <= cur < n and alive[cur] else -1
    goal = goal if 0 <= goal < n and alive[goal] else -1
    dc, dg = bfs(lambda i: fwd.get(i, ()), cur, n), bfs(lambda i: rev.get(i, ()), goal, n)
    near = np.flatnonzero(alive & (dc >= 0) & (dc <= pc["hops_cur"]))
    ids = sorted(near, key=lambda i: (dc[i], i))[: pc["nodes_near_cur"]]
    rest = set(np.flatnonzero(alive & (dg >= 0) & (dg <= pc["hops_goal"]))) - set(ids)
    ids = np.asarray(ids + sorted(rest, key=lambda i: (dg[i], i))[: pc["nodes_near_goal"]], np.int64)
    feats = np.zeros((len(ids), 6), np.float32)
    feats[:, 1:3] = np.column_stack(
        [np.where(dc[ids] >= 0, dc[ids] / 10, -1), np.where(dg[ids] >= 0, dg[ids] / 10, -1)]
    )
    feats[:, 5] = np.log1p((t - snap.created_t[ids]) / hz) / 10
    adj = np.array([[int(b) in fwd.get(int(a), ()) for b in ids] for a in ids], np.uint8).reshape(len(ids), len(ids))
    return ids, feats, adj


@torch.no_grad()
def caption_phi(win, b, goal, burnin, version):
    W = win["t"].shape[1]
    recent = np.array([win["new_node"][b, max(0, j - 9) : j + 1].max() for j in range(W)])
    f = f_inputs(
        win["c"][b],
        np.zeros((W, 128), np.float32),
        np.zeros((W, 8), np.float32),
        win["hud_vals"][b],
        win["hud_val_mask"][b],
        np.full(W, -1),
        recent,
        since_entry(win["node_id"][b]),
    )
    idx = np.maximum(np.arange(burnin, W)[:, None] - 7 + np.arange(8), 0)
    dev = next(version.net.parameters()).device
    x = torch.as_tensor(f[idx], device=dev)
    g = torch.as_tensor(np.broadcast_to(goal, (W - burnin, 945)).copy(), device=dev)
    return version.net.psi(x, g).float().cpu().numpy()


def resolve(win, lab, replay, snap, cfg, rng, clips=None, embed=None, version=None):
    hc, bi, hz = cfg["rewards"]["her"], cfg["learn"]["burnin"], cfg["runtime"]["tick_hz"]
    B, W = win["t"].shape
    n, cutoff = W - bi, len(replay) - int(cfg["learn"]["holdout_recent_min"] * 60 * hz)
    selected = rng.random(B) < hc["p"]
    if not selected.any() or snap is None:
        return None
    out = dict(
        g=replay.goal_inputs(win["goal_instance_id"][:, bi:]).copy(),
        instance=win["goal_instance_id"][:, bi:].copy(),
        valid=np.ones((B, n), bool),
        critic_weight=np.ones((B, n), np.float32),
        flags=win["flags"][:, bi:].copy(),
        lab={k: v.copy() for k, v in lab.items()},
        kind=np.zeros(B, np.uint8),
    )
    pl = {k: lab[k].copy() for k in ("node_desc", "nmask", "desc_goal", "goal_is_place")}
    pl.update(node_feats=win["planner_feats"][:, bi:].copy(), adj=win["planner_adj"][:, bi:].copy())
    pl.update(desc_cur=win["desc"][:, bi:].copy(), stats_valid=lab["nmask"].astype(bool).copy())
    out["plan"] = pl
    ll, period, history = out["lab"], max(2, round(1 / cfg["assessor"]["acc_pair_holdout_frac"])), None
    for b in np.flatnonzero(selected):
        tt, node = win["t"][b, bi:], win["node_id"][b, bi:]
        end, target, kind = n, -1, 1 if rng.random() < hc["node_frac"] else 2
        view = win["view_idx"][b, bi:]
        known = snap.known(node) & (view >= 0)
        known[known] &= view[known] < snap.view_count[node[known]]
        if kind == 1:
            if not known[0] or np.mean(~known) > hc["max_unknown_frac"]:
                continue
            start = int(np.searchsorted(replay.m["t"][: len(replay)], tt[0]))
            for k in rng.integers(hc["k_range"][0], hc["k_range"][1] + 1, hc["k_draws"]):
                future = start + int(k)
                if future >= cutoff or replay.m["pre_pca"][start : future + 1].any():
                    continue
                candidate = int(replay.m["node_id"][future])
                if snap.known(candidate) and snap.hops(int(node[0]), candidate) >= hc["min_hops"]:
                    target = candidate
                    break
            if target < 0:
                continue
            dist, hops = snap.dist_to(target), np.full(n, -1, np.int64)
            hops[known] = dist[node[known]]
            desc, ty, st = (
                snap.desc(target, 0).astype(np.float32),
                TYPE.index("navigate"),
                SUCCESS.index("node_reached"),
            )
            e_g, family = place_e_g(desc), FAMILY.index("place")
            phi = np.where(hops >= 0, np.exp(-np.maximum(hops, 0) / cfg["potential"]["hop_scale"]), 0).astype(
                np.float32
            )
            streak = 0
            for j in range(n):
                streak = streak + 1 if known[j] and hops[j] == 0 else 0
                if streak >= hc["node_completion_ticks"]:
                    end = j
                    break
        else:
            if clips is None or embed is None or version is None:
                continue
            if hc.get("caption_requires_validated_assessor") and version.w >= 1:
                continue
            eligible = [
                r
                for r in clips
                if tt[0] <= r["t_end"] < tt[-1]
                and r["t_end"] < cutoff
                and r["query_t"] // hz % period != 0
                and r["caption"].decode(errors="ignore").strip()
            ]
            if not eligible:
                continue
            clip = eligible[int(rng.integers(len(eligible)))]
            caption = clip["caption"].decode(errors="ignore").strip()
            e_g = np.asarray(embed([caption])[0], np.float32)
            end = int(np.searchsorted(tt, clip["t_end"]))
            desc, ty, st, family = None, TYPE.index("other"), SUCCESS.index("teacher_verify"), FAMILY.index("text")
        goal = encode_inputs(e_g, family, ty, st, None, None, 0, 0, 0, desc, None, None, 0, SOURCE.index("self"))
        if kind == 2:
            phi = caption_phi(win, b, goal, bi, version)
        physical = np.flatnonzero(ll["life_lost"][b] | ll["reset"][b])
        stop = min(end, int(physical[0]) if len(physical) else n)
        if kind == 1 and (hops[: stop + 1] < 0).any():
            phi[:] = 0
        out["kind"][b], out["instance"][b], out["g"][b] = kind, -1 - int(b), goal
        out["critic_weight"][b] = hc["critic_weight"]
        out["valid"][b, stop + 1 :] = False
        if kind == 1:
            out["valid"][b] &= known
        ll["completion"][b], ll["completion_paid"][b] = 0, 0
        if end < n and end == stop and not (ll["life_lost"][b, end] or ll["reset"][b, end]):
            ll["completion"][b, end], ll["completion_paid"][b, end] = 1, 1
        ll["mask"][b] |= ~out["valid"][b]
        ll["phi"][b], ll["phi_next"][b] = phi, np.r_[phi[1:], 0]
        if stop < n:
            ll["phi_next"][b, stop:] = 0
        ll["dijkstra_next"][b], ll["dijkstra_dist"][b], ll["plan_valid"][b] = 0, 0, False
        pl["desc_goal"][b], pl["goal_is_place"][b], pl["stats_valid"][b] = 0 if desc is None else desc, kind == 1, False
        for key in ("node_desc", "node_feats", "adj", "nmask"):
            pl[key][b] = 0
        if history is None:
            history = historical_edges(replay, snap, win["t"][selected, bi:].ravel())
        for j, tick in enumerate(tt):
            out["flags"][b, j] = pack_flags(
                ty,
                np.zeros(8),
                kind == 1,
                family,
                1,
                (tick - tt[0]) / (60 * hz),
                0,
                0,
                0,
                win["nocontrol"][b, bi + j],
                win["lag"][b, bi + j],
                0,
            )
            ids, feats, adj = neighborhood(snap, int(node[j]), target, int(tick), cfg, history[int(tick)])
            count = len(ids)
            pl["node_desc"][b, j, :count], pl["node_feats"][b, j, :count] = snap.desc(ids, 0), feats
            pl["adj"][b, j, :count, :count], pl["nmask"][b, j, :count] = adj, 1
            if kind == 1 and known[j] and hops[j] > 0:
                nxt = snap.dijkstra_next(int(node[j]), target)
                pos = np.flatnonzero(ids == nxt)
                ll["dijkstra_dist"][b, j] = hops[j]
                if len(pos) and out["valid"][b, j]:
                    ll["dijkstra_next"][b, j], ll["plan_valid"][b, j] = pos[0], True
        for key in ("node_desc", "nmask", "desc_goal", "goal_is_place"):
            ll[key][b] = pl[key][b]
    if not out["kind"].any():
        return None
    out["d"], out["g_sem"], out["local_valid"] = (
        dict(win),
        replay.goal_inputs(win["goal_instance_id"][:, bi:]),
        out["valid"],
    )
    out["wm_seg_id"] = np.array(
        [
            segments(win["goal_instance_id"][b, bi:], *(lab[k][b] for k in ("completion", "life_lost", "reset")))[0]
            for b in range(B)
        ],
        dtype=np.int64,
    )
    for key, value in (
        ("goal_instance_id", out["instance"]),
        ("flags", out["flags"]),
        ("planner_feats", pl["node_feats"]),
        ("planner_adj", pl["adj"]),
    ):
        out["d"][key] = win[key].copy()
        out["d"][key][:, bi:] = value
    return out
