"""Sealed hop probe: do the pilot's legs move Mario toward their goal nodes?

Reads <run>/score_rows.npy (step, inst, node, level, x, y, z, goal) written by the sealed Scoreboard. Node
centroids come from the rows where the agent was localised; for every row on a leg (goal >= 0) the
displacement over the next HORIZON decisions is projected on the unit vector to the goal node's centroid.
A random walk scores ~0, a perfect steer ~1. Also: the share of legs' goal nodes reached within 300 units.

Usage: python scripts/probe_hops.py <run_dir> [--horizon 5]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--horizon", type=int, default=5)
    args = ap.parse_args()
    rows = np.load(Path(args.run) / "score_rows.npy")
    if rows.shape[1] < 8:
        print("no goal column in score_rows.npy (older run)")
        return 1
    kind = rows[:, 8].astype(int) if rows.shape[1] > 8 else np.zeros(len(rows), dtype=int)
    step, inst, node, level, x, y, z, goal = rows[:, :8].T
    node, goal, inst, level = node.astype(int), goal.astype(int), inst.astype(int), level.astype(int)
    pos = np.stack([x, y, z], axis=1)
    cent: dict[tuple[int, int], np.ndarray] = {}
    for key in set(zip(node[node >= 0], level[node >= 0])):
        m = (node == key[0]) & (level == key[1])
        if m.sum() >= 3:
            cent[key] = pos[m].mean(axis=0)
    H = args.horizon
    cos_all, prog_all, near = [], [], []
    per_inst = {}
    per_kind = {}
    order = np.lexsort((step, inst))
    rows_i = {i: order[inst[order] == i] for i in np.unique(inst)}
    for i, idx in rows_i.items():
        st, nd, lv, ps, gl, kd = step[idx], node[idx], level[idx], pos[idx], goal[idx], kind[idx]
        for a in range(len(idx)):
            g = gl[a]
            if g < 0 or (g, lv[a]) not in cent:
                continue
            b = a + 1
            while b < len(idx) and st[b] - st[a] < H:
                b += 1
            if b >= len(idx) or st[b] - st[a] > 2 * H or lv[b] != lv[a]:
                continue
            c = cent[(g, lv[a])]
            to_goal = (c - ps[a])[[0, 2]]
            dist0 = np.linalg.norm(to_goal)
            if dist0 < 150:
                near.append(1)
                continue
            d = (ps[b] - ps[a])[[0, 2]]
            n = np.linalg.norm(d)
            cos_all.append(float(d @ to_goal / (n * dist0)) if n > 20 else 0.0)
            prog_all.append(float((dist0 - np.linalg.norm((c - ps[b])[[0, 2]])) / (st[b] - st[a])))
            per_inst.setdefault(int(i), []).append(cos_all[-1])
            if (lv[a] != 16 or ps[a][1] >= -100) and n > 60:          # on land and moving
                per_kind.setdefault(int(kd[a]) % 10, []).append(cos_all[-1])
                per_kind.setdefault(100 + int(kd[a]) // 10, []).append(cos_all[-1])   # by mode
    cos_all, prog_all = np.array(cos_all), np.array(prog_all)
    print(f"leg rows scored {len(cos_all)} (+{len(near)} already within 150 units); horizon {H} decisions")
    print(f"progress cosine {cos_all.mean():.3f} (share > 0.5: {(cos_all > 0.5).mean():.2f}, share < -0.5: {(cos_all < -0.5).mean():.2f})")
    print(f"units toward the goal per decision {prog_all.mean():.1f} (median {np.median(prog_all):.1f})")
    for i, v in sorted(per_inst.items()):
        print(f"  instance {i}: cos {np.mean(v):.3f} over {len(v)} rows")
    names = {0: "unknown", 1: "forward edge", 2: "reverse edge", 3: "same place", 100: "MODE pilot", 101: "MODE route replay",
             102: "MODE backwards program", 103: "MODE reckoned walk"}
    for k, v in sorted(per_kind.items()):
        print(f"  land & moving, hop {str(names.get(k, k)):13s}: cos {np.mean(v):+.3f} over {len(v)} rows (share > 0.5: {(np.array(v) > 0.5).mean():.2f})")
    # dead-reckoned walks that declared arrival at their point (mode 4): how far was the goal place really?
    at_point = (kind // 10 == 4) & (goal >= 0)
    if at_point.any():
        d = []
        for a in np.flatnonzero(at_point):
            key = (int(goal[a]), int(level[a]))
            if key in cent:
                d.append(float(np.linalg.norm((cent[key] - pos[a])[[0, 2]])))
        if d:
            d = np.array(d)
            print(f"reckoned point reached {len(d)} times: true distance to the goal place median {np.median(d):.0f} units, "
                  f"share < 300: {(d < 300).mean():.2f}, < 600: {(d < 600).mean():.2f}")
    # the agent's own path integration against the sealed track: per instance and odometry frame, the cosine
    # between odometric and true displacements over 10 / 30 sampled-row windows after one similarity alignment
    if rows.shape[1] >= 14:
        ofr, ox, oz = rows[:, 9].astype(int), rows[:, 10], rows[:, 11]
        res = {10: [], 30: []}
        for i in np.unique(inst):
            idx = order[inst[order] == i]
            for fr in np.unique(ofr[idx]):
                sel = idx[(ofr[idx] == fr) & (ofr[idx] >= 0)]
                if len(sel) < 40:
                    continue
                do = np.stack([np.diff(ox[sel]), np.diff(oz[sel])], 1)
                dt = np.stack([np.diff(x[sel]), np.diff(z[sel])], 1)
                zt = dt[:, 0] + 1j * dt[:, 1]
                best = None
                for refl in (1j, -1j):
                    zo = do[:, 0] + refl * do[:, 1]
                    den = (np.abs(zo) ** 2).sum()
                    if den < 1e-6:
                        continue
                    c = (np.conj(zo) * zt).sum() / den
                    fit = float(np.abs(c * zo - zt).sum())
                    if best is None or fit < best[0]:
                        best = (fit, c * zo)
                if best is None:
                    continue
                al = np.stack([np.real(best[1]), np.imag(best[1])], 1)
                for w in res:
                    for s in range(0, len(sel) - 1 - w, max(1, w // 3)):
                        d_o, d_t = al[s:s + w].sum(0), dt[s:s + w].sum(0)
                        n_o, n_t = np.linalg.norm(d_o), np.linalg.norm(d_t)
                        if n_t > 60.0 and n_o > 1e-6:
                            res[w].append(float(d_o @ d_t / (n_o * n_t)))
        for w, v in res.items():
            if v:
                v = np.array(v)
                print(f"odometry vs sealed track, {w}-row windows: cosine mean {v.mean():.3f} (share > 0.7: {(v > 0.7).mean():.2f}, n {len(v)})")
    # water share (the first scene's moat lies below y = -100), per instance, early vs late
    grounds = level == 16
    water = grounds & (y < -100)
    late = step > np.percentile(step, 50)
    print(f"water share (scene 16 rows): first half {water[grounds & ~late].mean():.2f}, second half {water[grounds & late].mean():.2f}; "
          f"per instance late: {[round(float(water[(inst == i) & grounds & late].mean()), 2) for i in np.unique(inst)]}")
    lj = Path(args.run) / "life.jsonl"
    if lj.exists():
        import json
        rows_j = [json.loads(l) for l in lj.read_text(encoding="utf-8").splitlines() if l.strip()]
        last = rows_j[-1]
        at, rp = last["atlas"], last["replay"]
        print(f"atlas: {at['nodes']} nodes, {at.get('views', 0) / max(1, at['nodes']):.2f} views/node, same edges {at.get('same_edges', 0)}, "
              f"still views {at.get('still_views', 0)}, {at['nodes'] / max(1e-6, last['minutes']):.0f} mints/min")
        print(f"valued windows {rp['valued_windows']} keys {rp.get('valued_keys')} unpinned {rp.get('valued_unpinned', 0)}")
        print(f"legs {last['arbiter']['legs']} hops {last['arbiter'].get('leg_hops')} fails: " +
              ", ".join(f"{k[4:]} {last['arbiter'][k]}" for k in ("leg_nochange", "leg_budget", "leg_noplan", "leg_death") if k in last["arbiter"]))
        ln = last["learner"]
        print(f"learner: upd {ln.get('updates')} heading acc {ln.get('acc_heading')} shuffled {ln.get('acc_heading_shuffled_goal')} "
              f"stick {ln.get('acc_stick')} shuffled {ln.get('acc_stick_shuffled_goal')}")
        print(f"scoreboard: {last.get('scoreboard')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
