import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_goals as eg
from couch.agent.ledger import PARAMS, label


def main():
    for run in sys.argv[1:]:
        store = Path(run) / "store"
        r, src, evs, led = label(store)
        D = eg.telemetry(run)
        n = json.load(open(store / "meta.json"))["n"]
        tick = np.fromfile(store / "tick.bin", np.int64)[:len(r) * n].reshape(-1, n)
        out = {"deaths": 0, "level_changes": 0, "positive_in_mask": 0, "negative_in_mask": 0, "examples": []}
        for b in range(n):
            lv = D["level"][:, b]
            marks = [(int(t), "death") for t in np.flatnonzero(D["dead0"][:, b])] + [(int(t), "level") for t in np.flatnonzero((lv[1:] != lv[:-1]) & (lv[1:] >= 0) & (lv[:-1] >= 0)) + 1]
            out["deaths"] += sum(k == "death" for _, k in marks)
            out["level_changes"] += sum(k == "level" for _, k in marks)
            ev = [(int(tick[e["tick"], b]), e) for e in evs if e["body"] == b and e["r"] != 0]
            for T, kind in marks:
                for t, e in ev:
                    if T <= t <= T + PARAMS["mask"] + (60 if kind == "death" else 0):
                        out["positive_in_mask" if e["r"] > 0 else "negative_in_mask"] += 1
                        if e["r"] > 0 and len(out["examples"]) < 10:
                            out["examples"].append({"body": b, "mark": T, "kind": kind, "event_tick": t, "field": e["field"], "r": e["r"]})
        print(run, json.dumps(out))


if __name__ == "__main__":
    main()
