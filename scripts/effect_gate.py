import argparse
import collections
import glob
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from couch.agent.chain import AFTER, EFFECT, EFFECTS
from couch.agent.verify import LUNA_BASE, sheet

R = Path("/home/yezus/agent/runs")
SHEET = ("This is one contact sheet of three numbered frames of a video game in time order (the number and time are in each frame's top-left corner): "
         "frame 1 just before the player's character started an attempt, frame 2 one second later, frame 3 three seconds later. The player expected this "
         "to happen: \"{expect}\". In seen, say briefly what changes from frame 1 to frames 2 and 3 (the character, other characters or creatures, objects; "
         "not the camera). yes only if the expected thing visibly happens in frame 2 or 3; no if it does not, or if you cannot tell.")


@lru_cache(None)
def pieces(run, b):
    out = []
    for f in sorted(glob.glob(str(R / run / "episodes" / f"e{b:02d}_*.npz"))):
        t = np.load(f)["tick"]
        if len(t):
            out.append((f, int(t[0]), int(t[-1])))
    return out


@lru_cache(4)
def piece(f):
    z = np.load(f)
    return z["tick"], z["jpg"], z["off"]


def still(run, b, t, side):
    for f, a, z in pieces(run, b):
        if a <= t <= z:
            tk, jpg, off = piece(f)
            i = int(np.searchsorted(tk, t, "right")) - 1 if side < 0 else int(np.searchsorted(tk, t))
            if 0 <= i < len(tk) and abs(int(tk[i]) - t) < 10:
                return int(tk[i]), cv2.imdecode(np.asarray(jpg[off[i]:off[i + 1]]), cv2.IMREAD_COLOR)[..., ::-1]
    return None


def book(run):
    out = {}
    for f in sorted(glob.glob(str(R / run / "route" / "chain_v*.json"))) + glob.glob(str(R / run / "chain.json")):
        for x in json.load(open(f)).get("experiments") or []:
            out.setdefault(x["id"], str(x.get("expect") or x.get("hypothesis") or ""))
    return out


def frames(runs, out):
    (out / "effects").mkdir(parents=True, exist_ok=True)
    rows = []
    for run in runs:
        ex = book(run)
        p = R / run / "experiments.jsonl"
        for r in (json.loads(l) for l in open(p) if '"experiment_fired"' in l) if p.exists() else ():
            t0, b = int(r["tick"]), int(r["env"])
            got = [still(run, b, t0, -1)] + [still(run, b, t0 + a, 1) for a in AFTER]
            if any(g is None for g in got) or not ex.get(r["id"]):
                continue
            mid = f"{run.replace('/', '_')}:{b}:{t0}:{r['id']}"
            np.savez_compressed(out / "effects" / f"{mid.replace(':', '_')}.npz", frames=np.stack([g[1] for g in got]), ticks=np.array([g[0] for g in got]))
            rows.append({"mid": mid, "run": run, "env": b, "tick": t0, "ref": r["id"], "tag": "experiment", "variant": r["variant"], "control": r["control"], "at": r["at"], "expect": ex[r["id"]], "ticks": [g[0] for g in got]})
    with open(out / "items.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print("items", len(rows), collections.Counter((r["ref"], r["control"]) for r in rows), flush=True)


def items(out):
    return [json.loads(l) for l in open(out / "items.jsonl")]


def shots(out, mid):
    return list(np.load(out / "effects" / f"{mid.replace(':', '_')}.npz")["frames"])


def shuffled(rows, seed=0):
    rng, ex = np.random.default_rng(seed), sorted({r["expect"] for r in rows})
    return [str(rng.choice([e for e in ex if e != r["expect"]])) for r in rows]


def done(path):
    return {json.loads(l)["key"]: json.loads(l) for l in open(path)} if path.exists() else {}


def qwen(out, workers=4):
    from couch.agent.s2 import Local
    rows, log = items(out), out / "qwen.jsonl"
    have = done(log)
    q = Local(temperature=0.0, workers=workers, timeout=180.0, max_tokens=300, log=str(log), instructions="Answer only with the requested JSON.")
    futs = []
    for r, sh in zip(rows, shuffled(rows)):
        for tag, ex in (("real", r["expect"]), ("shuffled", sh)):
            if f"{tag}|{r['mid']}" not in have:
                futs.append(q.ask(EFFECT.format(expect=ex), shots(out, r["mid"]), schema=EFFECTS, scale=2, key=f"{tag}|{r['mid']}"))
    for f in futs:
        f.result()
    q.close()
    print("qwen", len(futs), q.stats(), flush=True)


def pick(rows, n, seed=0):
    rng = np.random.default_rng(seed)
    by = collections.defaultdict(list)
    for k in rng.permutation(len(rows)):
        by[(rows[k]["ref"], rows[k]["control"])].append(int(k))
    out = []
    while len(out) < min(n, len(rows)):
        for key in sorted(by):
            if by[key] and len(out) < n:
                out.append(by[key].pop(0))
    return sorted(out)


def luna(out, n=50, per_min=4.0, mode="frames", src="luna.jsonl"):
    from couch.agent.s2 import S2
    rows = items(out)
    log = out / ("luna.jsonl" if mode == "frames" else "sheet.jsonl")
    have = done(log)
    ks = pick(rows, n) if mode == "frames" else [k for k, r in enumerate(rows) if r["mid"] in {v["key"] for v in done(out / src).values() if v.get("answer")}][:n]
    s2 = S2(model="gpt-6-luna", effort="low", instructions="Answer only with the requested JSON.", base=LUNA_BASE, workers=2, limit=2, timeout=60.0, max_weekly=99, log=str(log))
    futs, last = [], 0.0
    try:
        for k in ks:
            r = rows[k]
            if r["mid"] in have:
                continue
            while time.time() - last < 60.0 / per_min:
                time.sleep(0.5)
            last = time.time()
            if mode == "frames":
                futs.append(s2.ask(EFFECT.format(expect=r["expect"]), shots(out, r["mid"]), schema=EFFECTS, key=r["mid"], timeout=60.0))
            else:
                (out / "sheets").mkdir(exist_ok=True)
                path = out / "sheets" / f"{r['mid'].replace(':', '_')}.jpg"
                sheet(shots(out, r["mid"]), [0.0] + [a / 10 for a in AFTER], f"{r['mid']}", path, cols=3)
                futs.append(s2.ask(SHEET.format(expect=r["expect"]), [path], schema=EFFECTS, key=r["mid"], timeout=60.0))
            print(mode, len(futs), r["mid"], flush=True)
        for f in futs:
            f.result()
    finally:
        s2.close()
    print(mode, "calls", len(futs), "meter", s2.weekly, flush=True)


def yes(v):
    a = (v or {}).get("answer")
    return bool(a["yes"]) if isinstance(a, dict) and "yes" in a else None


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po, pa, pb = (a == b).mean(), a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def report(out):
    rows = items(out)
    q, lu, sh = done(out / "qwen.jsonl"), done(out / "luna.jsonl"), done(out / "sheet.jsonl")
    res = {"items": len(rows), "by_experiment": dict(collections.Counter(f"{r['ref']}|{'control' if r['control'] else 'variant'}" for r in rows))}
    qr = [(r, yes(q.get(f"real|{r['mid']}")), yes(q.get(f"shuffled|{r['mid']}"))) for r in rows]
    qr = [x for x in qr if x[1] is not None and x[2] is not None]
    res["qwen"] = {"n": len(qr), "yes_real": sum(x[1] for x in qr), "yes_shuffled_expect": sum(x[2] for x in qr),
                   "variant_yes": [sum(x[1] for x in qr if not x[0]["control"]), sum(not x[0]["control"] for x in qr)], "control_yes": [sum(x[1] for x in qr if x[0]["control"]), sum(x[0]["control"] for x in qr)]}
    lr = [(r, yes(lu.get(r["mid"]))) for r in rows if yes(lu.get(r["mid"])) is not None]
    res["luna"] = {"n": len(lr), "yes": sum(x[1] for x in lr), "variant_yes": [sum(x[1] for x in lr if not x[0]["control"]), sum(not x[0]["control"] for x in lr)],
                   "control_yes": [sum(x[1] for x in lr if x[0]["control"]), sum(x[0]["control"] for x in lr)],
                   "by_experiment": {k: [sum(x[1] for x in lr if x[0]["ref"] == k), sum(x[0]["ref"] == k for x in lr)] for k in sorted({x[0]["ref"] for x in lr})},
                   "failed_calls": sum(1 for r in rows if r["mid"] in lu and yes(lu[r["mid"]]) is None)}
    both = [(x[1], yes(q.get(f"real|{x[0]['mid']}"))) for x in lr if yes(q.get(f"real|{x[0]['mid']}")) is not None]
    res["luna_vs_qwen"] = {"n": len(both), "agree": float(np.mean([a == b for a, b in both])) if both else None, "kappa": kappa(*zip(*both)) if len(both) > 1 else None}
    pr = [(x[1], yes(sh.get(x[0]["mid"]))) for x in lr if yes(sh.get(x[0]["mid"])) is not None]
    rng = np.random.default_rng(0)
    perm = [b for b in rng.permutation([b for _, b in pr])] if pr else []
    res["luna_vs_blind_sheet"] = {"n": len(pr), "agree": float(np.mean([a == b for a, b in pr])) if pr else None, "kappa": kappa(*zip(*pr)) if len(pr) > 1 else None,
                                  "both_yes": sum(a and b for a, b in pr), "first_yes": sum(a for a, _ in pr), "sheet_yes": sum(b for _, b in pr),
                                  "agree_shuffled_pairing": float(np.mean([a == b for (a, _), b in zip(pr, perm)])) if pr else None}
    res["positives"] = {"luna_yes": res["luna"]["yes"], "confirmed_by_sheet": res["luna_vs_blind_sheet"]["both_yes"], "qwen_yes_all": res["qwen"]["yes_real"]}
    res["examples"] = [{"mid": x[0]["mid"], "expect": x[0]["expect"][:120], "control": x[0]["control"], "luna": x[1], "seen": (lu[x[0]["mid"]].get("answer") or {}).get("seen"), "sheet": yes(sh.get(x[0]["mid"]))} for x in lr if x[1]][:12]
    (out / "gate.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def effects(out):
    rows, lu, sh = items(out), done(out / "luna.jsonl"), done(out / "sheet.jsonl")
    with open(out / "effects.jsonl", "w") as fh:
        for r in rows:
            y = yes(lu.get(r["mid"]))
            if y is not None:
                fh.write(json.dumps({"kind": "effect", "env": r["env"], "tick": r["tick"], "mid": r["mid"], "run": r["run"], "tag": r["tag"], "ref": r["ref"], "expect": r["expect"], "control": r["control"],
                                     "yes": y, "sheet": yes(sh.get(r["mid"])), "why": "yes" if y else "no", "seen": (lu[r["mid"]].get("answer") or {}).get("seen")}) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("frames", "qwen", "luna", "sheet", "report", "effects"))
    ap.add_argument("--runs", default="s4/full/run,s4/n1")
    ap.add_argument("--out", default=str(R / "s4/opp/O3"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--per-min", type=float, default=4.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == "frames":
        frames(a.runs.split(","), out)
    elif a.mode == "qwen":
        qwen(out)
    elif a.mode in ("luna", "sheet"):
        luna(out, a.n, a.per_min, "frames" if a.mode == "luna" else "sheet")
    elif a.mode == "report":
        report(out)
    else:
        effects(out)
