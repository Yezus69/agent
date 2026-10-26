import argparse
import json
from pathlib import Path

import numpy as np

TRACE = np.dtype([("tick", "<i8"), ("body", "<i2"), ("src", "u1"), ("ptick", "<i8"), ("pver", "<i4"), ("ver", "<i4"), ("pad", "i1", (9,))])
ROW = np.dtype([("t", np.int32), ("body", np.int16), ("try", np.int32), ("y", np.int8), ("held", np.int8), ("g", np.float32, 4), ("h0", np.float16, 256), ("pads", np.int8, (20, 9))])


def jl(p):
    p = Path(p)
    return [json.loads(x) for x in open(p) if x.strip()] if p.exists() else []


def walk(run, did=None):
    d = Path(run) / "two"
    applied, tries, prompts, answers, asks = jl(d / "applied.jsonl"), jl(d / "tries.jsonl"), jl(d / "prompts.jsonl"), jl(d / "answers.jsonl"), jl(d / "asks.jsonl")
    forced, learn = jl(d / "forced.jsonl"), jl(d / "learn.jsonl")
    rows = np.fromfile(d / "rows.bin", ROW) if (d / "rows.bin").exists() else np.zeros(0, ROW)
    tr = np.fromfile(Path(run) / "trace.bin", TRACE)
    stored = set(rows["try"].tolist())
    pick = None
    for a in applied:
        if a["fate"] != "try" or (did is not None and a["did"] != did):
            continue
        ts = [t for t in tries if t["did"] == a["did"] and t.get("outcome") not in (None, "censored")]
        nxt = [p for p in prompts if p["body"] == a["body"] and p["t"] > max([t.get("fade", t["end"]) for t in ts], default=10 ** 9)]
        if ts and nxt and any(t["id"] in stored for t in ts) and (did is not None or any(t["outcome"] in ("success", "arrival") for t in ts)):
            pick = (a, ts, nxt[0])
            break
    if pick is None:
        return {"walk": None}
    a, ts, nxt = pick
    i = a["body"]
    out = {"body": i, "did": a["did"], "ask": next((x for x in asks if x["body"] == i and x["t"] == a["asked"]), None),
           "prompt_key": f"play:{i}:{a['asked']}", "answer": next((x for x in answers if x["body"] == i and x["asked"] == a["asked"]), None), "applied": a, "tries": ts}
    out["tile"] = str(d / "tiles" / f"{a['did']}.jpg") if (d / "tiles" / f"{a['did']}.jpg").exists() else None
    out["forced"] = [f for f in forced if f["try"] in {t["id"] for t in ts}]
    out["next_prompt"] = {"key": nxt["key"], "hands": [ln for ln in nxt["text"].split("\n") if "hands:" in ln and ("try " in ln or "dropped" in ln)][-3:]}
    links = []
    for t in ts:
        r = rows[rows["try"] == t["id"]]
        if not len(r):
            continue
        sent = {int(x["tick"]): x["pad"] for x in tr[tr["body"] == i] if t["start"] - 1 <= x["tick"] <= t["end"] + 25}
        same = all(all((sent.get(int(t0) + 1 + k, np.full(9, -9)) == r["pads"][j][k]).all() for k in range(20)) for j, t0 in enumerate(r["t"]))
        end = t.get("fade", t["end"])
        y_ok = all(int(y) == int(t["outcome"] in ("success", "arrival") and end - 22 <= t0 < end) for t0, y in zip(r["t"], r["y"]))
        links.append({"try": t["id"], "outcome": t["outcome"], "rows": int(len(r)), "positives": int(r["y"].sum()), "first_t": int(r["t"][0]), "last_t": int(r["t"][-1]), "pads_equal_trace": bool(same), "labels_follow_rule": bool(y_ok)})
    out["rows"] = links
    first = min((t["end"] for t in ts), default=0)
    ups = [u for u in learn if u.get("kind") == "update"]
    out["updates"] = {"total": len(ups), "first": ups[0] if ups else None, "last": ups[-1] if ups else None}
    ch = []
    for u0, u1 in zip(ups, ups[1:]):
        for p0, p1 in zip(u0.get("probes", []), u1.get("probes", [])):
            if (p0["t"], p0["body"]) == (p1["t"], p1["body"]) and (p0["best_dp"] != p1["best_dp"] or p0["rank_pick_dp"] != p1["rank_pick_dp"]):
                ch.append({"steps": [u0["steps"], u1["steps"]], "probe": [p0["t"], p0["body"]], "best_dp": [p0["best_dp"], p1["best_dp"]], "rank_pick_dp": [p0["rank_pick_dp"], p1["rank_pick_dp"]],
                           "p_pick": [p0["p_pick"], p1["p_pick"]]})
    out["changed_choice"] = ch[:5]
    out["oracle"] = "Route.oracle is set only by --oracle on|shuffled; see the run's command"
    return out


def note(run):
    nb, d = Path(run) / "notebook", Path(run) / "two"
    notes, refl = jl(nb / "notes.jsonl"), jl(d / "reflections.jsonl")
    ok = [r for r in refl if r.get("ok")]
    if not notes or not ok:
        return {"notes": len(notes), "rewrites": len(ok)}
    text = (nb / "notebook.md").read_text()
    words = lambda s: {w for w in "".join(c if c.isalnum() else " " for c in s.lower()).split() if len(w) > 3}
    best = max(notes, key=lambda r: len(words(r["note"]) & words(text)) / max(1, len(words(r["note"]))))
    return {"notes": len(notes), "rewrites": len(ok), "note": best, "overlap": round(len(words(best["note"]) & words(text)) / max(1, len(words(best["note"]))), 3),
            "rewrite": {k: ok[-1][k] for k in ("time", "key", "notes", "frames")}, "notebook_head": text[:600]}


def main():
    ap = argparse.ArgumentParser(description="Q3 C0-d: walk one thinker answer end to end and one note through a rewrite, from a learning run's logs")
    ap.add_argument("run")
    ap.add_argument("--did", type=int)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"answer": walk(a.run, a.did), "note": note(a.run)}
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, default=str)[:4000])


if __name__ == "__main__":
    main()
