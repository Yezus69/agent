import glob
import json
import sys
from pathlib import Path

import numpy as np

POST, LEVEL, TOPY, ONTOP = np.array([260.0, 1920.0]), 9, 940.0, 100.0


def jl(p):
    out = []
    for line in open(p) if Path(p).exists() else ():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def telem(run):
    fs = sorted(glob.glob(str(run / "telem" / "t*.npz")))
    if not fs:
        return None
    zs = [np.load(f) for f in fs]
    return int(Path(fs[0]).stem[1:]), np.concatenate([z["level"] for z in zs]), np.concatenate([z["pos"] for z in zs])


def at(T, i, t):
    if T is None or not 0 <= t - T[0] < len(T[1]):
        return None
    lv, p = int(T[1][t - T[0], i]), T[2][t - T[0], i]
    d = float(np.hypot(p[0] - POST[0], p[2] - POST[1]))
    return {"lv": lv, "d": round(d), "y": round(float(p[1])), "top": lv == LEVEL and d < ONTOP and p[1] > TOPY}


def size(b):
    return f"{b[2]:.1f}x{b[3]:.1f}" if b else "-"


def audit(run):
    ev, T = jl(run / "events.jsonl"), telem(run)
    att = [r for r in ev if r["kind"] == "attempt"]
    oks = [r for r in ev if r["kind"] == "attempt_ok"]
    print(f"== {run}  attempts {len(att)}  ATTEMPT_OK {len(oks)}  telemetry {'none' if T is None else f'ticks {T[0]}..{T[0] + len(T[1]) - 1}'}")
    rows = []
    for o in oks:
        c = [r for r in att if r["env"] == o["env"] and r.get("success") and r["seen"] <= o["seen"]]
        r = min(c, key=lambda r: o["seen"] - r["seen"]) if c else {}
        a, s = r.get("answer") or {}, r.get("second")
        x = {"env": o["env"], "tick": o["tick"], "verdict_tick": r.get("tick"), "why": r.get("why"), "box": size(r.get("box")), "box0": size(r.get("box0")),
             "identity": "prior" if r.get("confirmed") else f"same-look:{r.get('identity')}", "first": f"{r.get('verdict')} marked={a.get('marked')} quad={a.get('quadrant')}",
             "second": "none" if s is None else f"yes={s.get('yes')} object={s.get('object')!r}", "tel_mark": at(T, o["env"], o["tick"]), "tel_verdict": at(T, o["env"], r["tick"]) if r else None}
        rows.append(x)
        print(json.dumps(x))
    unv = [r for r in att if r["verdict"] == "unverified"]
    top = lambda x: bool((x["tel_mark"] or {}).get("top") or (x["tel_verdict"] or {}).get("top"))
    plaus = lambda b: b != "-" and float(b.split("x")[0]) >= 8 and float(b.split("x")[1]) >= 16
    s = {"run": str(run), "attempt_ok": len(rows), "prior_identity": sum(x["identity"] == "prior" for x in rows), "box_ok": sum(plaus(x["box"]) and plaus(x["box0"]) for x in rows),
         "second_yes": sum(x["second"].startswith("yes=True") for x in rows), "telemetry_on_top": sum(top(x) for x in rows), "telemetry_unknown": sum(x["tel_mark"] is None for x in rows),
         "min_d": min((x["tel_mark"]["d"] for x in rows if x["tel_mark"]), default=None),
         "unverified": len(unv), "unverified_by": {k: sum(k in (r.get("refuse") or []) for r in unv) for k in ("identity", "box", "strict", "skip")},
         "unverified_on_top": sum(bool((at(T, r["env"], r["tick"]) or {}).get("top")) for r in unv)}
    print("SUM " + json.dumps(s))
    return s


if __name__ == "__main__":
    for p in sys.argv[1:] or sorted(glob.glob("runs/s5/loop/run*/run")):
        audit(Path(p))
