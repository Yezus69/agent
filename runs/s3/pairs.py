import glob, json, sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, ".")
from couch.agent.s2 import S2

out = Path(sys.argv[1]); n = int(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(1)
eps = []
for run in ("runs/d1/e4/off", "runs/d1/e4/on2", "runs/s3/dev1", "runs/s3/dev2", "runs/s3/dev3"):
    for f in sorted(glob.glob(f"{run}/episodes/*.npz")):
        tr = Path(f.replace("episodes", "eval_trace"))
        if tr.exists():
            eps.append((f, str(tr)))
pairs = []
while len(pairs) < n:
    f, trf = eps[rng.integers(len(eps))]
    z, t = np.load(f), np.load(trf)
    tk = z["tick"]
    ok = [k for k in range(len(tk)) if tk[k] < len(t["y"]) and t["level"][tk[k]] == 9 and z["dark"][k] > 30]
    if len(ok) < 20:
        continue
    a, b = rng.choice(ok, 2, replace=False)
    if abs(int(tk[a]) - int(tk[b])) < 100:
        continue
    ya, yb = float(t["y"][tk[a]]), float(t["y"][tk[b]])
    kind = "far" if abs(ya - yb) > 300 else ("tie" if abs(ya - yb) < 60 else "mid")
    if kind == "mid" or (kind == "tie" and rng.random() < 0.6):
        continue
    dec = lambda k: cv2.imdecode(np.frombuffer(bytes(z["jpg"][z["off"][k]:z["off"][k + 1]]), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
    pairs.append((f, int(tk[a]), int(tk[b]), ya, yb, kind, dec(a), dec(b)))
ASKP = ("Two frames (A first, B second) from the same Super Mario 64 run in Bob-omb Battlefield, taken at different moments. "
        "Judge ONLY from what is visible (Mario's surroundings, how far below the field, water, fences and other landmarks appear, the slope Mario stands on). "
        "In which frame is Mario standing higher above the lowest ground of the level? Answer A, B, or same if you cannot tell a clear difference.")
SCH = {"type": "object", "additionalProperties": False, "required": ["higher", "why"], "properties": {"higher": {"type": "string", "enum": ["A", "B", "same"]}, "why": {"type": "string"}}}
s2 = S2(log=str(out / "s2.jsonl"), workers=10)
futs = [(p, s2.ask(ASKP, [p[6], p[7]], schema=SCH, key=f"pair{j}", scale=2)) for j, p in enumerate(pairs)]
res = []
for p, fu in futs:
    try:
        a = fu.result(300)
    except Exception:
        a = None
    truth = "same" if p[5] == "tie" else ("A" if p[3] > p[4] else "B")
    res.append({"f": p[0], "ta": p[1], "tb": p[2], "ya": p[3], "yb": p[4], "kind": p[5], "truth": truth, "luna": (a or {}).get("higher"), "why": (a or {}).get("why")})
json.dump(res, open(out / "pairs.json", "w"), indent=0)
far = [r for r in res if r["kind"] == "far" and r["luna"]]
tie = [r for r in res if r["kind"] == "tie" and r["luna"]]
print(json.dumps({"far": len(far), "far_right": sum(r["luna"] == r["truth"] for r in far), "far_wrong": sum(r["luna"] not in (r["truth"], "same") for r in far), "far_same": sum(r["luna"] == "same" for r in far),
                  "tie": len(tie), "tie_same": sum(r["luna"] == "same" for r in tie)}))
