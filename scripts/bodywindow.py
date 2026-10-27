import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent import body

TRACE = np.dtype([("tick", "<i8"), ("body", "<i2"), ("src", "u1"), ("ptick", "<i8"), ("pver", "<i4"), ("ver", "<i4"), ("pad", "i1", (9,))])
BUTTONS = ["A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START"]


def rows(p):
    p = Path(p)
    return [json.loads(x) for x in open(p) if x.strip()] if p.exists() else []


def main():
    p = argparse.ArgumentParser(description="D025/D026 first window (protocol 4): updates, action-dependent scores, buttons fired by experiments, the executed-pad link (closed-loop steered decisions apart), labels; one arm")
    p.add_argument("run")
    a = p.parse_args()
    run = Path(a.run)
    D = np.fromfile(run / "body" / "decisions.bin", body.dec_dtype(9))
    ups = [r for r in rows(run / "body" / "learn.jsonl") if r.get("kind") == "update"]
    spreads = [q["spread"] for r in ups for q in r.get("probes", [])]
    xp = D[D["xp"]]
    first10 = xp["exe"][:, :10, 1:]
    out = {"decisions": int(len(D)), "experiments": int(len(xp)), "labelled": int((D["y"] >= 0).sum()), "updates_logged": len(ups), "last_update": ups[-1]["steps"] if ups else 0,
           "probe_spread_median": float(np.median(spreads)) if spreads else None, "probe_spread_zero_share": float(np.mean(np.array(spreads) == 0)) if spreads else None,
           "experiments_pressing": {b: round(float(first10[:, :, k].any(1).mean()), 3) for k, b in enumerate(BUTTONS)} if len(xp) else None,
           "q_spread_logged_median": float(np.median(D["q"].astype(np.float32).max(1) - D["q"].astype(np.float32).min(1))) if len(D) else None}
    tp = run / "trace.bin"
    if tp.exists() and len(D):
        tr = np.fromfile(tp, TRACE)
        pad = {(int(x["body"]), int(x["tick"])): x["pad"] for x in tr}
        k = np.arange(len(D))
        pk = D["futs"][k, D["pick"]]
        closed = {(r["body"], r["t"]) for r in rows(run / "body" / "steered.jsonl") if r.get("kind") == "decision" and r.get("loop")}
        ok_c = ok_e = n = nl = ok_l = 0
        for j in range(len(D)):
            seq = [pad.get((int(D["body"][j]), int(D["t"][j]) + u)) for u in range(1, 21)]
            if any(s is None for s in seq):
                continue
            seq = np.stack(seq)
            ok_e += bool((seq == D["exe"][j]).all())
            if (int(D["body"][j]), int(D["t"][j])) in closed:
                nl += 1
                ok_l += bool((seq[:3] == pk[j, :3]).all())
                continue
            n += 1
            ok_c += bool((seq[:10] == pk[j, :10]).all())
        out["executed_link"] = {"checked": n, "sent_equals_candidate_first10": ok_c, "stored_exe_equals_sent_20": ok_e, "closed_loop_checked": nl, "closed_loop_sent_equals_candidate_first3": ok_l}
    c = D["cons"]
    out["consequence_rates"] = {name: round(float(np.nanmean(c[:, j])), 4) if (~np.isnan(c[:, j])).any() else None for j, name in enumerate(body.CONS)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
