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
             102: "MODE backwards program"}
    for k, v in sorted(per_kind.items()):
        print(f"  land & moving, hop {names.get(k, k):13s}: cos {np.mean(v):+.3f} over {len(v)} rows (share > 0.5: {(np.array(v) > 0.5).mean():.2f})")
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
