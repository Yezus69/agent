import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import senses
from couch.agent import climb
from couch.agent.motor import Head

READS = ("g", "A", "died", "next", "t", "trunc", "settled")


def check(run, c, cap):
    n, count, tick, flag, tok, dark = senses.store(run / "store")
    R = len(count)
    online = {}
    for r in map(json.loads, open(run / "climb" / "log.jsonl")):
        if r["kind"] == "fade":
            online.setdefault(r["body"], []).append((r["a"], r["b"], r["fade_kind"], r["paid"]))
    out = {"bodies": n, "rows": R, "agree": 0, "fades_online": 0, "fades_offline": 0, "differ": []}
    for i in range(n):
        ev, _, _ = senses.own(count, flag, tok, i, c, cap, dark)
        off = [(x["start"], x["end"], x["kind"], bool(x.get("paid"))) for x in ev if x["end"] + climb.WIN < R]
        on = [x for x in online.get(i, []) if x[1] + climb.WIN < R]
        out["fades_online"] += len(on)
        out["fades_offline"] += len(off)
        if on == off:
            out["agree"] += 1
        else:
            out["differ"].append({"body": i, "online": on[:5], "offline": off[:5]})
    return out


def main():
    ap = argparse.ArgumentParser(description="Q2 C0'-f: one goal decision of couch.agent.climb end to end, from the run's own log, replay and store")
    ap.add_argument("run")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="only compare the fades the learner logged online with scripts/senses.py own() on the run's store")
    a = ap.parse_args()
    run = Path(a.run)
    if a.check:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        res = check(run, sd["c"], sd["cap"])
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps(res))
        return
    rows = [json.loads(x) for x in open(run / "climb" / "log.jsonl")]
    D = {k: v for k, v in np.load(run / "climb" / "replay.npz").items()}
    probe = next(r for r in rows if r["kind"] == "probe" and not r["died"])
    j, i, t0, tn = probe["j"], probe["body"], probe["t0"], probe["tn"]
    k = int(D["next"][j])
    rec = lambda m: np.frombuffer(open(run / "climb" / "tokens.bin", "rb").read()[m * climb.REC:(m + 1) * climb.REC], np.int8).reshape(3, 15, 20, 64)
    tok3 = rec(j)
    n, count, tick, flag, tok, dark = senses.store(run / "store")
    assert int(tick[t0, i]) == t0
    store_sha = [hashlib.sha1(np.ascontiguousarray(tok[t0 - 2 + m, i]).tobytes()).hexdigest()[:16] for m in range(3)]
    rec_sha = [hashlib.sha1(tok3[m].tobytes()).hexdigest()[:16] for m in range(3)]
    paid = [e for e in probe["events"] if e["paid"]][0]
    pa, pb = paid["a"], paid["b"]
    before = [int(x) for x in count[max(0, pa - climb.LOOK):pa, i, 2] if x >= 0][-climb.PRE:]
    window = [int(x) for x in count[pb:pb + climb.WIN, i, 2]]
    pads = np.fromfile(run / "store" / "pad.bin", np.int8)
    nf = len(pads) // (len(count) * n)
    pads = pads[:len(count) * n * nf].reshape(len(count), n, nf)
    chunks = [r for r in rows if r["kind"] == "positive" and r["body"] == i and pa in r["onsets"]]
    ups = [{"steps": r["steps"], **p} for r in rows if r["kind"] == "qupdate" for p in r.get("probes", []) if p["j"] == j]
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    q = climb.qhead()
    q.load_state_dict(sd["q"])
    x = torch.as_tensor(tok3[None])
    with torch.no_grad():
        qv = q(x)[0][0]
        if sd["parent"] is not None:
            head = Head().eval()
            head.load_state_dict(sd["parent"])
            logp = head(x)[0].log_softmax(1)[0]
        else:
            logp = torch.zeros(304)
    s = logp + sd["beta"] * qv
    if sd["parent"] is not None:
        p = s.softmax(0)
        s = s.clone()
        if p[:300].sum() >= p[300:].sum():
            s[300:] = -1e9
        else:
            s[:300] = -1e9
    g = int(D["g"][j])
    out = {
        "decision": {"replay_row": j, "body": i, "tick": t0, "goal": g, "parent_choice": int(D["k0"][j]), "propensity": float(D["prop"][j]), "next_decision": k, "next_tick": int(D["t"][k]) if k >= 0 else None},
        "tokens": {"replay_record_sha1": rec_sha, "store_rows": [t0 - 2, t0 - 1, t0], "store_sha1": store_sha, "match": rec_sha == store_sha},
        "pads_executed_t0_to_fade": pads[t0:pa, i].tolist()[:40], "pads_rows": [t0, pa],
        "chunks_paid_by_this_arrival": [{"t": r["t"], "p_before": r["p"], "pads": r["pads"]} for r in chunks][:3],
        "fade": paid, "lives": {"reference_readings": before, "reference": int(np.bincount(before).argmax()) if before else None, "window_b_to_b60": window,
                                "lows_below_ref": int(sum(1 for v in window if 0 <= v < (np.bincount(before).argmax() if before else -1)))},
        "pay": {"A": float(D["A"][j]), "died": bool(D["died"][j]), "events_in_interval": probe["events"]},
        "update_reads": {c: (D[c][j].item() if hasattr(D[c][j], "item") else D[c][j]) for c in READS} | {"tokens": f"climb/tokens.bin records {j} and {k}"},
        "target_and_updates": ups,
        "choice_now": {"goal_score_argmax": int(s.argmax()), "q_g": round(float(qv[g]), 5), "q_rank_g": int((qv > qv[g]).sum()), "beta": sd["beta"], "changed_from_parent": int(s.argmax()) != int(D["k0"][j])},
        "oracle": "off: drive.py sets Route.oracle only when --oracle is not 'off'; the command passes no --oracle",
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out)[:4000])


if __name__ == "__main__":
    main()
