import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_goals as eg
from loopon_v1 import truth

CASTLE = (6, 16, 26)


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()] if Path(p).exists() else []


def body_rows(run):
    run = Path(run)
    D = eg.telemetry(run)
    n, T = D["n"], D["T"]
    led = jl(run / "ledger.jsonl")
    goals = jl(run / "goals.jsonl")
    att = jl(run / "attempts.jsonl")
    rows = []
    for b in range(n):
        dead, _ = truth({k: D[k] for k in ("level", "alive", "stars", "dead0", "health", "action")}, b)
        lv, x = D["level"][:, b], D["pos"][:, b, 0]
        st = D["stars"][:, b].astype(np.int64)
        stars = int(np.clip(np.diff(st[st >= 0]), 0, None).sum()) if (st >= 0).sum() > 1 else 0
        coin = 0.0
        for e in led:
            if e.get("body") == b and e.get("field") == "coins" and 0 <= e["tick"] < T:
                d = e["new"] - e["old"]
                if d > 0 and int(lv[e["tick"]]) in CASTLE:
                    continue
                coin += 0.01 * d
        ok = lv >= 0
        mins = ok.sum() / 600.0
        prev = np.r_[-1, lv[:-1]]
        castle = int(((prev == 16) & (lv == 6)).sum())
        course = int(((prev == 6) & (lv == 9)).sum())
        inpr = (lv == 6) & (x <= -3300)
        painting = int((inpr & ~np.r_[False, inpr[:-1]]).sum())
        arrived = sum(1 for g in goals if g.get("kind") == "end" and g.get("body") == b and g.get("why") == "arrived")
        tries = [a for a in att if a.get("body") == b and "reward" in a]
        rows.append({"body": b, "minutes": float(mins), "deaths": len(dead), "stars": stars, "coins_net": round(coin, 4), "objective": -0.5 * len(dead) + stars + coin, "castle": castle, "painting": painting, "course": course,
                     "arrived": arrived, "attempts": len(tries), "attempt_success": sum(1 for a in tries if a["reward"] >= 1)})
    return rows


def rate(rows, key, per=1.0, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    num, den = np.array([r[key] for r in rows], float), np.array([r["minutes"] for r in rows], float) / per
    full = num.sum() / max(den.sum(), 1e-9)
    idx = rng.integers(0, len(rows), (B, len(rows)))
    v = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-9)
    return {"value": round(float(full), 5), "ci90": [round(float(np.percentile(v, 5)), 5), round(float(np.percentile(v, 95)), 5)]}


def diff(ra, rb, key, per=1.0, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    f = lambda rows, idx: np.array([rows[i][key] for i in idx], float).sum() / max(np.array([rows[i]["minutes"] for i in idx], float).sum() / per, 1e-9)
    v = [f(ra, rng.integers(0, len(ra), len(ra))) - f(rb, rng.integers(0, len(rb), len(rb))) for _ in range(B)]
    return {"diff": round(f(ra, range(len(ra))) - f(rb, range(len(rb))), 5), "ci90": [round(float(np.percentile(v, 5)), 5), round(float(np.percentile(v, 95)), 5)]}


KEYS = (("objective", 1.0), ("deaths", 1.0), ("castle", 60.0), ("painting", 60.0), ("course", 60.0), ("arrived", 60.0), ("attempts", 60.0), ("coins_net", 1.0))


def main():
    arms = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    rows = {k: body_rows(v) for k, v in arms.items()}
    out = {"arms": arms, "per_arm": {k: {"bodies": len(r), "body_minutes": round(sum(x["minutes"] for x in r), 1), "events": {e: int(sum(x[e] for x in r)) for e in ("deaths", "stars", "castle", "painting", "course", "arrived", "attempts", "attempt_success")}}
                                     | {f"{key}_per_{'min' if per == 1 else 'hour'}": rate(r, key, per) for key, per in KEYS} for k, r in rows.items()}}
    names = list(rows)
    out["vs_first_control"] = {}
    for k in names[1:]:
        out["vs_first_control"][f"{names[0]}-{k}"] = {key: diff(rows[names[0]], rows[k], key, per) for key, per in KEYS}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
