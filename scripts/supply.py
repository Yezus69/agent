import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder import stage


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
    rows = []
    for a in range(0, T - 1, bin_ticks):
        b = min(T - 1, a + bin_ticks)
        bh = (b - a) * n / 36000
        rows.append({"ticks": [a, b], "body_hours": round(bh, 2), "bob_entries": int(bob[a:b].sum()), "room_entries": int(room[a:b].sum()),
                     "bob_per_bh": round(bob[a:b].sum() / bh, 2), "room_per_bh": round(room[a:b].sum() / bh, 2), "bob_share_of_ticks": round(float((S[a:b] == 4).mean()), 4)})
    return {"run": str(run), "ticks": int(T), "bodies": int(n), "bob_entries": int(bob.sum()), "room_entries": int(room.sum()),
            "bob_per_room_entry": round(bob.sum() / max(1, room.sum()), 3), "bins": rows}


def main():
    ap = argparse.ArgumentParser(description="evaluation only: course and painting-room entries per body-hour of training play, from the run's telemetry")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--bin", type=int, default=6000)
    a = ap.parse_args()
    for r in a.runs:
        print(json.dumps(supply(r, a.bin)))


if __name__ == "__main__":
    main()
