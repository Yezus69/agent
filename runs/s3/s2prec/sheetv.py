import json
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "runs/s3/s2prec")
from scripts.film import sheet
from sheets import draw


def main(v, which="false", n=20):
    z = np.load("runs/s3/s2prec/evalset.npz")
    e = {k: z[k] for k in z.files}
    rs = [json.loads(l) for l in open(f"runs/s3/s2prec/out/{v}.jsonl")]
    if v.startswith("V1"):
        v0 = {r["i"]: r["point"] for r in map(json.loads, open("runs/s3/s2prec/out/V0.jsonl"))}
        rs = [r | {"shown": r["point"] or v0[r["i"]]} for r in rs]
    if which == "false":
        rs = [r for r in rs if r["point"] is not None and not r["true"]]
    elif which == "miss":
        rs = [r for r in rs if r["set"] in ("P", "X") and not r["true"]]
    rs = sorted(rs, key=lambda r: (r["set"] != "R", r["set"], r["i"]))[:n]
    fr = [draw(e["frames"][r["i"]], {"zc": e["zc"][r["i"]], "pu": e["pu"][r["i"]], "pv": e["pv"][r["i"]], "tv205": e["tv205"][r["i"]], "point": np.array(r.get("shown") or r["point"] or [np.nan, np.nan])}) for r in rs]
    lab = [f"{r['i']} {r['set']} y{e['y'][r['i']]:.0f} d{e['dist'][r['i']]:.0f} {str((r['answer'] or {}).get('target') or (r['answer'] or {}).get('index'))[:24]}" for r in rs]
    sheet(fr, lab, f"runs/s3/s2prec/sheets/{v}_{which}.png", cols=5)
    for r in rs:
        a = r["answer"] or {}
        print(r["i"], r["set"], r["point"], "|", a.get("target"), "|", (a.get("evidence") or a.get("why") or "")[:160], "|", (r.get("check") or {}).get("why", "")[:120])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "false")
