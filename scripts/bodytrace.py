import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent import body
from couch.agent.motor import Dyn
from couch.agent.policy import grow

FACT = [25] + [2] * 8


def rows(p):
    p = Path(p)
    return [json.loads(x) for x in open(p) if x.strip()] if p.exists() else []


def main():
    p = argparse.ArgumentParser(description="the D025 trace: one thinker step walked from its ask to a changed ranking, from the learn arm's own logs")
    p.add_argument("run", help="the learn arm's run directory")
    p.add_argument("--parent", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run = Path(a.run)
    b = run / "body"
    D = np.fromfile(b / "decisions.bin", body.dec_dtype(len(FACT)))
    steps = [s for s in rows(b / "steps.jsonl") if s.get("label") and s.get("grade")]
    pick = None
    for s in steps:
        mine = D[(D["step"] == s["id"]) & D["xp"] & (D["y"] >= 0)]
        if len(mine):
            pick = (s, mine)
            if s["label"]["y"] == 1.0:
                break
    out = {"decisions": int(len(D)), "experiments": int(D["xp"].sum()), "labelled": int((D["y"] >= 0).sum()), "steps_logged": len(rows(b / "steps.jsonl")), "graded_steps": len(steps)}
    if pick is None:
        out["walk"] = None
        Path(a.out).write_text(json.dumps(out, indent=1))
        print(json.dumps(out))
        return
    s, mine = pick
    ans = {(r["body"], r["asked"]): r for r in rows(b / "answers.jsonl")}
    asks = {(r["body"], r["t"]): r for r in rows(b / "asks.jsonl")}
    prompts = {r["key"]: r for r in rows(b / "prompts.jsonl")}
    planned = next((r for r in ans.values() if r.get("did") == s["plan"]), None)
    graded = ans.get((s["body"], s["grade"]["ask"]))
    gp = prompts.get(f"play:{s['body']}:{s['grade']['ask']}", {})
    allm = D[D["step"] == s["id"]]
    d = mine[0]
    exe_ok = bool((d["exe"][:body.EVERY] == d["futs"][d["pick"], :body.EVERY]).all())
    walk = {"step": {k: s.get(k) for k in ("id", "body", "do", "done_when", "within", "start", "end", "why", "grade", "own", "label", "ask")},
            "plan_ask": {"ask": asks.get((s["body"], s["ask"])), "answer_secs": planned and planned["secs"], "plan": planned and (planned["answer"] or {}).get("plan"), "hint": planned and [(planned["answer"] or {}).get("hint_x"), (planned["answer"] or {}).get("hint_y")]},
            "grade_ask": {"ask": asks.get((s["body"], s["grade"]["ask"])), "offered_ids": gp.get("grade"), "prompt_excerpt": gp.get("text", "").split("STEPS TO GRADE")[-1][:400], "grades": graded and (graded["answer"] or {}).get("grades")},
            "decisions": [{"t": int(x["t"]), "xp": bool(x["xp"]), "pick": int(x["pick"]), "prop": round(float(x["prop"]), 4), "y": float(x["y"]), "did": int(x["did"]), "c": int(x["c"]),
                           "air10": float(x["cons"][body.CONS.index("air10")]), "fade20": float(x["cons"][body.CONS.index("fade20")]), "goals": int(x["gmask"].sum())} for x in allm],
            "example": {"t": int(d["t"]), "pick": int(d["pick"]), "prop": round(float(d["prop"]), 4), "y": float(d["y"]), "executed_equals_candidate_first_10": exe_ok,
                        "A_presses_in_executed": int(d["exe"][:, 1].sum()), "credit_rule": f"t {int(d['t'])} <= at {s['label']['at']}"}}
    ups = [r for r in rows(b / "learn.jsonl") if r.get("kind") == "update"]
    checks = [r for r in rows(b / "learn.jsonl") if r.get("kind") == "check"]
    walk["updates"] = {"logged": len(ups), "first": ups[0] if ups else None, "last": {k: v for k, v in (ups[-1] if ups else {}).items() if k != "probes"}, "checks": checks}
    fin = b / "final.pt"
    if fin.exists():
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        sd = torch.load(a.parent, map_location="cpu", weights_only=False)
        dyn = Dyn(FACT).to(dev).eval()
        dyn.load_state_dict(grow(dyn.state_dict(), sd["dyn"]), strict=False)
        ck = torch.load(fin, map_location="cpu", weights_only=False)
        from couch.agent.words import Words
        w = Words(dev)
        c = w.embed([ck["words"][int(d["c"])]]).to(dev)
        h0 = torch.as_tensor(d["h0"][None], device=dev).float()
        futs = torch.as_tensor(d["futs"][None].astype(np.int64), device=dev)
        x = body.feat(dyn, h0, futs)
        res = {}
        for name, state in (("initial", None), ("final", ck["heads"])):
            hd = body.Heads().to(dev).eval()
            if state is not None:
                hd.load_state_dict(state)
            with torch.no_grad():
                q = hd.q(x, c)[0].cpu().numpy()
            res[name] = {"argmax": int(q.argmax()), "rank_of_executed": int((q > q[int(d["pick"])]).sum()), "spread": round(float(q.max() - q.min()), 5)}
        walk["changed_choice"] = res | {"changed": res["initial"]["argmax"] != res["final"]["argmax"] or res["initial"]["rank_of_executed"] != res["final"]["rank_of_executed"]}
    out["walk"] = walk
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, default=str)[:3000])


if __name__ == "__main__":
    main()
