import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder import stage

PAINTING = (-5171.0, -706.0, -176.0)


def near(pos):
    x, z = pos[..., 0], pos[..., 2]
    dz = np.maximum(0.0, np.maximum(PAINTING[1] - z, z - PAINTING[2]))
    return np.hypot(x - PAINTING[0], dz)


def load(run):
    fs = sorted((Path(run) / "telem").glob("t*.npz"))
    D = [np.load(f) for f in fs]
    return {c: np.concatenate([d[c] for d in D]) for c in ("level", "pos")} if D else None


def supply(run, bin_ticks=6000):
    D = load(run)
    if D is None:
        return None
    S = stage(D["level"], D["pos"])
    T, n = S.shape
    into = lambda k: (S[1:] == k) & (S[:-1] != k) & (S[:-1] > 0)
    bob, room = into(4), into(3)
    d = np.where(S == 3, near(D["pos"]), np.inf)
    visits = []
    for i in range(n):
        on = np.flatnonzero(S[:, i] == 3)
        for seg in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1) if len(on) else []:
            visits.append((int(seg[0]), float(d[seg, i].min()), bool((S[seg[-1] + 1:seg[-1] + 2, i] == 4).any())))
    visits = np.array(visits) if visits else np.zeros((0, 3))
    rows = []
    for a in range(0, T - 1, bin_ticks):
        b = min(T - 1, a + bin_ticks)
        bh = (b - a) * n / 36000
        v = visits[(visits[:, 0] >= a) & (visits[:, 0] < b)] if len(visits) else visits
        rows.append({"visits": int(len(v)), "near400": int((v[:, 1] < 400).sum()) if len(v) else 0, "near200": int((v[:, 1] < 200).sum()) if len(v) else 0,
                     "visits_to_bob": int(v[:, 2].sum()) if len(v) else 0, "ticks": [a, b], "body_hours": round(bh, 2), "bob_entries": int(bob[a:b].sum()), "room_entries": int(room[a:b].sum()),
                     "bob_per_bh": round(bob[a:b].sum() / bh, 2), "room_per_bh": round(room[a:b].sum() / bh, 2), "bob_share_of_ticks": round(float((S[a:b] == 4).mean()), 4)})
    return {"run": str(run), "ticks": int(T), "bodies": int(n), "bob_entries": int(bob.sum()), "room_entries": int(room.sum()),
            "bob_per_room_entry": round(bob.sum() / max(1, room.sum()), 3), "visits": int(len(visits)),
            "near400_share": round(float((visits[:, 1] < 400).mean()), 3) if len(visits) else None, "near200_share": round(float((visits[:, 1] < 200).mean()), 3) if len(visits) else None,
            "bins": rows}


def main():
    ap = argparse.ArgumentParser(description="evaluation only: course and painting-room entries per body-hour of training play, from the run's telemetry")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--bin", type=int, default=6000)
    a = ap.parse_args()
    for r in a.runs:
        print(json.dumps(supply(r, a.bin)))


if __name__ == "__main__":
    main()
