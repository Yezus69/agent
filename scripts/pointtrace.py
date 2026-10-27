import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bodywindow import TRACE
from couch.agent import point


def rows(p):
    p = Path(p)
    return [json.loads(x) for x in open(p) if x.strip()] if p.exists() else []


def store(run):
    s = Path(run) / "store"
    n = json.load(open(s / "meta.json"))["n"]
    R = min((s / "tick.bin").stat().st_size // (8 * n), (s / "tok.bin").stat().st_size // (19200 * n))
    return np.memmap(s / "tick.bin", np.int64, "r", shape=(R, n)), np.memmap(s / "tok.bin", np.int8, "r", shape=(R, n, 15, 20, 64))


def tok_at(st, b, t):
    tick, tok = st
    r = np.flatnonzero(tick[:, b] == t)
    return np.array(tok[r[0], b]) if len(r) else None


def pick(b):
    steps = {s["id"]: s for s in rows(b / "steps.jsonl")}
    sd = rows(b / "steered.jsonl")
    on = [r for r in rows(b / "steer.jsonl") if r["on"]]
    for loop, graded in ((True, True), (True, False), (False, True), (False, False)):
        for r in sd:
            s = steps.get(r.get("step"))
            if r["kind"] == "decision" and s is not None and (r["loop"] or not loop) and (s.get("grade") or s.get("own") or not graded) and any(o["step"] == s["id"] for o in on):
                return s, r
    return None, None


def main():
    p = argparse.ArgumentParser(description="the D026 trace: one Terra answer walked from its named things to stored labels, pointer updates, the estimate on a later frame, the smoothed steer target, the planner's goal, the sent pads and the step's grade")
    p.add_argument("run", help="the arm's run directory")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run = Path(a.run)
    b = run / "body"
    s, dec = pick(b)
    out = {"things_answers": sum(r.get("kind") == "answer" for r in rows(b / "things.jsonl")), "steer_rows": len(rows(b / "steer.jsonl")), "steered_rows": len(rows(b / "steered.jsonl")),
           "point_checks": [r for r in rows(b / "learn.jsonl") if r.get("kind") == "point"]}
    if s is None:
        out["walk"] = None
        Path(a.out).write_text(json.dumps(out, indent=1))
        print(json.dumps(out)[:2000])
        return
    things = rows(b / "things.jsonl")
    ans = next(r for r in things if r.get("kind") == "answer" and r["did"] == s["plan"])
    stored = next((r for r in things if r.get("kind") == "stored" and r["did"] == s["plan"]), None)
    raw = next((r for r in rows(b / "answers.jsonl") if r.get("did") == s["plan"]), {})
    st = store(run)
    tk = tok_at(st, s["body"], ans["t"])
    thing = next(o for o in ans["things"] if o["name"] == s["target"])
    walk = {"1 answer": {"body": s["body"], "asked": ans["t"], "landed": ans["landed"], "secs": raw.get("secs"), "things": (raw.get("answer") or {}).get("things"),
                         "plan": [{k: x.get(k) for k in ("do", "target", "within_s")} for x in (raw.get("answer") or {}).get("plan", [])]},
            "2 stored labels": {"rows": ans["things"], "held_out_body": ans["held"], "stored": stored, "store_tok_sha_at_ask_tick": hashlib.sha1(tk.tobytes()).hexdigest()[:12] if tk is not None else None,
                                "equal": stored is not None and tk is not None and stored["sha"] == hashlib.sha1(tk.tobytes()).hexdigest()[:12]}}
    ck = run / "body" / "final.pt"
    if ck.exists() and tk is not None:
        from couch.agent.words import Words
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        ps = torch.load(ck, map_location="cpu", weights_only=False).get("point") or {}
        P = Words(dev).embed([thing["name"]]).to(dev)
        X = point.tokens(torch.as_tensor(tk[None], device=dev))
        res = {}
        for name in ("init", "live"):
            if name in ps:
                net = point.Ground().to(dev).eval()
                net.load_state_dict(ps[name])
                with torch.no_grad():
                    xy, m = point.locate(net(X, P).softmax(1))
                res[name] = {"estimate": [round(float(v), 1) for v in xy[0]], "conf": round(float(m[0]), 4), "err_px": round(float(np.hypot(*(xy[0].cpu().numpy() - [thing["x"], thing["y"]]))), 1)}
        walk["3 pointer update"] = {"terra_point": [thing["x"], thing["y"]], "phrase": thing["name"], "before_training": res.get("init"), "final_head": res.get("live"), "steps": ps.get("steps"),
                                    "trained_on": not ans["held"]}
    st_rows = [r for r in rows(b / "steer.jsonl") if r["step"] == s["id"]]
    walk["4-5 later frames"] = [{k: r[k] for k in ("t", "est", "conf", "goal", "on")} | {"s_after_ask": round((r["t"] - ans["t"]) / 10, 1)} for r in st_rows[:12]]
    rep = [r for r in rows(b / "steered.jsonl") if r["kind"] == "replan" and r["body"] == s["body"] and dec["t"] < r["t"] < dec["t"] + 10]
    walk["6 planner goal"] = {"decision": dec, "replans": rep}
    tp = run / "trace.bin"
    if tp.exists():
        tr = np.fromfile(tp, TRACE)
        tr = tr[tr["body"] == s["body"]]
        pad = {int(x["tick"]): x["pad"].tolist() for x in tr if dec["t"] < x["tick"] <= dec["t"] + 12}
        sent = {"decision": [pad.get(dec["t"] + u) for u in (1, 2, 3)], "decision_pads": dec["pads"]}
        sent |= {f"replan_{r['t']}": {"sent": [pad.get(r["t"] + u) for u in range(1, min(3, dec["t"] + 10 - r["t"]) + 1)], "planned": r["pads"]} for r in rep}
        sent["all_equal"] = sent["decision"] == dec["pads"] and all(v["sent"] == v["planned"][:len(v["sent"])] for k, v in sent.items() if k.startswith("replan_"))
        walk["7 sent pads"] = sent
    walk["8 grade"] = {k: s.get(k) for k in ("id", "do", "target", "start", "end", "why", "grade", "own", "label")}
    out["walk"] = walk
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(walk, default=str)[:4000])


if __name__ == "__main__":
    main()
