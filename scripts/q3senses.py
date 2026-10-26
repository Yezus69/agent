import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import ladder
from senses import film

TAIL, NEAR_S = 30, 100


def jl(p):
    p = Path(p)
    return [json.loads(x) for x in open(p) if x.strip()] if p.exists() else []


def sync(runs, out, k=12):
    rows = [r | {"run": str(run)} for run in runs for r in jl(Path(run) / "two" / "applied.jsonl") if r["fate"] == "try" and (Path(run) / "two" / "tiles" / f"{r['did']}.jpg").exists()]
    if not rows:
        return {"tiles": 0}
    age = np.array([r["applied"] - r["asked"] for r in rows])
    p50, p90 = np.percentile(age, [50, 90])
    rng, pick = np.random.default_rng(0), []
    for q in (p50, p90):
        near = sorted(range(len(rows)), key=lambda j: (abs(age[j] - q), rng.random()))
        pick += [rows[j] for j in near if rows[j] not in pick][:k]
    W, H, L = 640, 240, 16
    img = Image.new("RGB", (2 * W, -(-len(pick) // 2) * (H + L)))
    d = ImageDraw.Draw(img)
    for c, r in enumerate(pick):
        x, y = (c % 2) * W, (c // 2) * (H + L)
        img.paste(Image.open(Path(r["run"]) / "two" / "tiles" / f"{r['did']}.jpg").resize((W, H)), (x, y + L))
        d.text((x + 2, y + 1), f"#{c + 1} {Path(r['run']).name} b{r['body']} age {(r['applied'] - r['asked']) / 10:.1f} s: '{r.get('target', '')}'"[:90], fill=(255, 255, 0))
    img.save(Path(out) / "sync_sheet.jpg", quality=85)
    rec = [{"n": c + 1, "run": r["run"], "body": r["body"], "did": r["did"], "age_s": (r["applied"] - r["asked"]) / 10, "x": r["x"], "y": r["y"], "carried": r["carried"], "target": r.get("target")} for c, r in enumerate(pick)]
    (Path(out) / "sync_tiles.json").write_text(json.dumps(rec, indent=1))
    return {"tiles": len(pick), "age_p50_s": round(float(p50) / 10, 1), "age_p90_s": round(float(p90) / 10, 1), "applied_tries": len(rows)}


def outcomes(runs, out, Q, B, seed=0):
    k = Q["obstacle"]["transition"] if Q["obstacle"] else ladder.ZONES.index(Q["fallback"]["deepest_over_band"]) if Q.get("fallback") else None
    if k is None:
        return {"transition": None}
    by = {(b["run"], b["body"]): b for b in B}
    T = []
    for run in runs:
        for r in jl(Path(run) / "two" / "tries.jsonl"):
            b = by.get((str(run), r["body"]))
            if b is None or r.get("outcome") in (None, "censored", "reset", "unread") or r["start"] >= len(b["Z"]) or b["Z"][r["start"]] != k:
                continue
            end = r.get("fade", r["end"])
            r |= {"run": str(run), "own": r["outcome"] in ("success", "arrival"), "pass": any(w == "pass" and r["start"] <= e <= end + TAIL for s, e, w in b["visits"][k])}
            T.append(r)
    own, ev = np.array([r["own"] for r in T], bool), np.array([r["pass"] for r in T], bool)
    res = {"transition": k, "from": ladder.ZONES[k], "to": ladder.ZONES[k + 1], "tries": len(T), "own_positive": int(own.sum()), "evaluator_pass": int(ev.sum()), "both": int((own & ev).sum()),
           "precision": round(float((own & ev).sum() / max(own.sum(), 1)), 4), "recall": round(float((own & ev).sum() / max(ev.sum(), 1)), 4),
           "outcomes": {o: int(sum(r["outcome"] == o for r in T)) for o in sorted({r["outcome"] for r in T})}}
    rng = np.random.default_rng(seed)
    rows = []
    for want in (True, False):
        pool = [r for r in T if r["own"] == want]
        for r in [pool[j] for j in sorted(rng.permutation(len(pool))[:12])]:
            end = r.get("fade", r["end"])
            rows.append((r["run"], r["body"], (r["start"], (r["start"] + end) // 2, end, end + TAIL), f"try {r['id']} {r['outcome']} pass={r['pass']} '{r['target'][:28]}'"))
    if rows:
        film(rows, Path(out) / "tries_sheet.jpg", None)
    (Path(out) / "tries_at_zone.json").write_text(json.dumps(T, indent=1))
    return res


def deaths(runs, B, win=100):
    tel, own, arr, hit, fp = 0, 0, 0, 0, 0
    for run in runs:
        F = jl(Path(run) / "two" / "fades.jsonl")
        for b in [b for b in B if b["run"] == str(run)]:
            dd = [f["a"] for f in F if f["body"] == b["body"] and f["kind"] == "death"]
            aa = [f["a"] for f in F if f["body"] == b["body"] and f["kind"] == "arrival"]
            tel += len(b["deaths"])
            own += len(dd)
            hit += sum(any(0 <= a - t <= win for a in dd) for t in b["deaths"])
            arr += sum(any(0 <= a - t <= win for a in aa) and not any(0 <= a - t <= win for a in dd) for t in b["deaths"])
            fp += sum(not any(0 <= a - t <= win for t in b["deaths"]) for a in dd)
    return {"telemetry_deaths": tel, "own_deaths": own, "recall": round(hit / max(tel, 1), 4), "own_without_a_health_death": fp, "paid_as_arrival": arr}


def main():
    ap = argparse.ArgumentParser(description="Q3 C0-c (evaluation only): the carried points against the thinker's phrase, the try-outcome rule against the evaluator's pass, the death rule")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--hours", default="wall")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Q, B = ladder.q3(a.runs, a.hours)
    res = {"sync": sync(a.runs, a.out), "tries": outcomes(a.runs, a.out, Q, B), "deaths": deaths(a.runs, B), "obstacle": Q["obstacle"], "fallback": Q.get("fallback")}
    (Path(a.out) / "senses.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"sync": res["sync"], "rest": "in senses.json, opened after the sync sheet is counted"}))


if __name__ == "__main__":
    main()
