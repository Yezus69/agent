import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

WIN, HZ, ROOM = 9000, 10.0, -3300.0


def rows(p):
    p = Path(p)
    return [json.loads(x) for x in open(p) if x.strip().startswith("{")] if p.exists() else []


def kinds(steps):
    from couch.agent.player import Ledger
    out = []
    for s in steps:
        w = Ledger.words(s["do"])
        best, score = None, 0.6
        for r in out:
            j = len(w & r["w"]) / max(1, len(w | r["w"]))
            if j >= score:
                best, score = r, j
        if best is None:
            best = {"do": s["do"], "w": w, "graded": 0, "yes": 0, "partly": 0, "no": 0, "died": 0, "arrival": 0}
            out.append(best)
        g = (s.get("grade") or {}).get("worked")
        if g:
            best["graded"] += 1
            best[g] += 1
        if s.get("own") in ("died", "arrival"):
            best[s["own"]] += 1
    return sorted([{k: v for k, v in r.items() if k != "w"} | {"yes_rate": round(r["yes"] / r["graded"], 3) if r["graded"] else None} for r in out], key=lambda r: -r["graded"])


def room(run, n_win):
    try:
        from ladder import visits, zone
        from landings import telemetry
        D = telemetry(run)
    except Exception as e:
        return {"error": repr(e)[:200]}
    T, m = D["level"].shape
    vis = np.zeros(n_win, int)
    pas = np.zeros(n_win, int)
    for i in range(m):
        Z = zone(D["level"][:, i], D["pos"][:, i], D["action"][:, i], ROOM)
        hp, act = D["health"][:, i].astype(int), D["action"][:, i].astype(np.int64)
        deaths = list(np.flatnonzero((hp[:-1] >= 0x100) & (hp[1:] < 0x100) & (act[1:] != 0)) + 1)
        for s, e, why in visits(Z, deaths, 2):
            w = min(n_win - 1, s // WIN)
            vis[w] += 1
            pas[w] += why == "pass"
    return {"visits": vis.tolist(), "passes": pas.tolist(), "ticks": int(T), "bodies": int(m)}


def arm(run, log):
    run = Path(run)
    b = run / "body"
    checks = [r for r in rows(b / "learn.jsonl") if r.get("kind") == "check"]
    steps = rows(b / "steps.jsonl")
    fades = rows(b / "fades.jsonl")
    meter = rows(b / "meter.jsonl")
    mins = [r for r in rows(log) if "minutes" in r]
    T = max([int(r.get("tick", 0)) for r in mins] + [1])
    n_win = max(1, int(np.ceil(T / WIN)))
    W = []
    for k in range(n_win):
        lo, hi = k * WIN, (k + 1) * WIN
        st = [s for s in steps if lo <= (s.get("end") or 0) < hi]
        gr = [s for s in st if (s.get("grade") or {}).get("worked")]
        mm = [r for r in mins if lo < int(r.get("tick", 0)) <= hi]
        dec, xp = sum(r.get("decisions", 0) for r in mm), sum(r.get("experiments", 0) for r in mm)
        alive = [r["alive_body_min"] for r in mins if "alive_body_min" in r and int(r.get("tick", 0)) <= hi]
        alive0 = [r["alive_body_min"] for r in mins if "alive_body_min" in r and int(r.get("tick", 0)) <= lo]
        am = (alive[-1] if alive else 0) - (alive0[-1] if alive0 else 0)
        deaths = sum(1 for f in fades if f.get("kind") == "death" and lo <= int(f.get("a", f.get("t", 0))) < hi)
        ck = [c for c in checks if lo + 10 < c["t"] <= hi + 10]
        c = ck[-1] if ck else {}
        W.append({"window": k, "minutes": [lo / 600, hi / 600], "steps_graded": len(gr), "worked_yes": round(sum(s["grade"]["worked"] == "yes" for s in gr) / len(gr), 3) if gr else None,
                  "worked_partly": round(sum(s["grade"]["worked"] == "partly" for s in gr) / len(gr), 3) if gr else None, "own_died": sum(s.get("own") == "died" for s in st),
                  "own_arrival": sum(s.get("own") == "arrival" for s in st), "deaths": deaths, "alive_body_min": round(am, 1), "deaths_per_min": round(deaths / am, 4) if am else None,
                  "decisions": dec, "experiment_share": round(xp / dec, 3) if dec else None, **{k2: c.get(k2) for k2 in ("q_auc_ctrl", "q_auc_base", "c_auc_ctrl", "c_auc_base", "r_auc_ctrl", "r_auc_base", "q_n", "q_pos", "q_neg", "gate", "w", "held_xp")}})
    rm = room(run, n_win)
    if "visits" in rm:
        for k, w in enumerate(W):
            w["room_visits"], w["room_passes"] = rm["visits"][k], rm["passes"][k]
            w["room_passes_per_visit"] = round(rm["passes"][k] / rm["visits"][k], 4) if rm["visits"][k] else None
    w0 = next((r["weekly"] for r in meter if r.get("start")), None)
    wl = [r["weekly"] for r in meter if r.get("weekly") is not None]
    gall = [s for s in steps if (s.get("grade") or {}).get("worked")]
    tot = {"ticks": T, "body_hours": round(T * 8 / 36000, 2), "steps": len(steps), "graded": len(gall), "worked_yes": round(sum(s["grade"]["worked"] == "yes" for s in gall) / len(gall), 3) if gall else None,
           "points": (wl[-1] - w0) if wl and w0 is not None else None, "meter": [w0, wl[-1] if wl else None], "room": rm if "error" in rm else {"visits": int(sum(rm["visits"])), "passes": int(sum(rm["passes"]))}}
    return {"windows": W, "kinds": kinds(steps)[:12], "totals": tot}


def plot(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    panels = [("q_auc_ctrl", "Q within-state AUC (held-out experiments)"), ("c_auc_ctrl", "C within-state AUC, airborne in 1 s"), ("r_auc_ctrl", "R within-state AUC, reached at 2 s"),
              ("worked_yes", "Terra: share of graded steps done"), ("room_passes_per_visit", "castle -> painting room passes per visit (evaluator)"), ("deaths_per_min", "deaths per body-minute alive")]
    for a, (k, title) in zip(ax.flat, panels):
        for name, color in (("learn", "#1f77b4"), ("twin", "#d62728")):
            if name not in out:
                continue
            W = out[name]["windows"]
            x = [w["minutes"][1] for w in W]
            a.plot(x, [w.get(k) if w.get(k) is not None else np.nan for w in W], "o-", color=color, label=name)
            if k.endswith("_ctrl"):
                a.plot(x, [w.get(k.replace("ctrl", "base")) if w.get(k.replace("ctrl", "base")) is not None else np.nan for w in W], "x:", color=color, alpha=0.6, label=name + " shuffled head")
        a.set_title(title, fontsize=10)
        a.set_xlabel("game minutes")
        a.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    p = argparse.ArgumentParser(description="the D025 run's curves per arm and 15-min window (the agent's own logs; the painting-room passes come from telemetry and are evaluation only)")
    p.add_argument("stamp", help="the launch directory holding learn/, twin/, learn.log and twin.log; or a curves .json with --plot-only")
    p.add_argument("--out", required=True)
    p.add_argument("--plot-only", type=int, default=0, help="draw the chart from an existing curves json (run with a python that has matplotlib)")
    a = p.parse_args()
    if a.plot_only:
        plot(json.loads(Path(a.stamp).read_text()), Path(a.out))
        return
    s = Path(a.stamp)
    out = {name: arm(s / name, s / f"{name}.log") for name in ("learn", "twin") if (s / name).exists()}
    Path(a.out).write_text(json.dumps(out, indent=1))
    try:
        plot(out, Path(a.out).with_suffix(".png"))
    except ImportError:
        pass
    for name, r in out.items():
        print(name, json.dumps(r["totals"]))
        for w in r["windows"]:
            print(" ", json.dumps({k: v for k, v in w.items() if v is not None}))


if __name__ == "__main__":
    main()
