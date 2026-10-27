import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

WIN, PWIN, HZ, ROOM, MOAT, HOLD = 9000, 3000, 10.0, -3300.0, 16, 10
SHORE = r"\b(bank|shore\w*|sand\w*|beach|edge|land|dry|grass\w*|slope|ramp|steps|ledge|ground|stone platform)\b"
VERBS = [("exit water", r"\b(climb|jump|get|hop)\w* out\b|\bout of the (water|moat)\b|\bleave the (water|moat)\b"), ("look/camera", r"\b(look|camera|locate|find|search)\w*\b"),
         ("swim", r"\b(swim|swam|dive|surface)\w*\b"), ("jump/climb", r"\b(jump|climb|hop)\w*\b"), ("advance/press", r"\b(press|advance|dismiss|tap|talk)\w*\b"),
         ("run/walk", r"\b(run|walk|follow|go|head|move|approach|cross|enter|turn|step|land)\w*\b")]
TARGETS = [("dialogue", r"\b(dialog\w*|message|lakitu|text|toad|talk)\b"), ("water surface", r"\bsurface\b"), ("shore/bank", SHORE), ("painting", r"\bpainting\w*\b"),
           ("star/key door", r"\b(star|keyhole|key|locked)\b[^.]*\bdoor\b"), ("door", r"\bdoors?\b"), ("stairs/carpet", r"\b(stair\w*|carpet\w*|landing|upstairs)\b"),
           ("castle/bridge/entrance", r"\b(castle|bridge|entrance)\b"), ("tree/pole", r"\b(tree|pole)\b")]
WATERISH = r"\b(swim|swam|water|moat|surface|out of)\b"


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


def kind(do):
    t = do.lower()
    verb, tgt = next((n for n, rx in VERBS if re.search(rx, t)), "other"), "other"
    for n, rx in TARGETS:
        if re.search(rx, t) and not (n == "water surface" and re.search(SHORE, t)) and not (n == "shore/bank" and not re.search(WATERISH, t) and verb != "exit water"):
            tgt = n
            break
    if tgt == "dialogue":
        return "dialogue/message"
    if verb == "look/camera":
        return "look/camera for " + tgt
    return f"{'exit water' if tgt == 'shore/bank' and verb in ('jump/climb', 'run/walk') else verb} -> {tgt}"


def share(st):
    gr = [s for s in st if (s.get("grade") or {}).get("worked")]
    return {"graded": len(gr), "done_share": round(sum(s["grade"]["worked"] == "yes" for s in gr) / len(gr), 3) if gr else None}


def moat(D, n_win):
    from landings import GROUP
    act, lv, hp = D["action"].astype(np.int64), D["level"], D["health"].astype(int)
    g, valid = act & GROUP, act != 0
    water = (lv == MOAT) & (g == 0x0C0) & valid & (hp >= 0x100)
    ground = (lv == MOAT) & ((g == 0) | (g == 0x40)) & valid & (hp >= 0x100)
    T, n = lv.shape
    exits, durs = np.zeros(n_win, int), [[] for _ in range(n_win)]
    for b in range(n):
        t = 0
        while t < T:
            if not water[t, b]:
                t += 1
                continue
            t0, run, u, end, how = t, 0, t, T, "end"
            while u < T:
                if lv[u, b] != MOAT or act[u, b] == 0 or hp[u, b] < 0x100:
                    end, how = u, "left"
                    break
                run = run + 1 if ground[u, b] else 0
                if run >= HOLD:
                    end, how = u - HOLD + 1, "exit"
                    break
                u += 1
            if how == "exit":
                exits[min(n_win - 1, end // WIN)] += 1
                durs[min(n_win - 1, t0 // WIN)].append((end - t0) / HZ)
            t = end + HOLD if how == "exit" else max(end, t0 + 1)
    ticks = [int(water[k * WIN:(k + 1) * WIN].sum()) for k in range(n_win)]
    return [{"moat_ticks": t, "moat_body_hours": round(t / HZ / 3600, 3), "moat_exits": int(e), "moat_exits_per_moat_body_hour": round(e * HZ * 3600 / t, 1) if t else None, "moat_median_s_to_exit": round(float(np.median(d)), 1) if d else None}
            for t, e, d in zip(ticks, exits, durs)]


RATES = {"done_target": ("target_yes", "target_graded", 1), "target_graded_share": ("target_graded", "target_steps", 1),
         "target_yes_per_all_steps": ("target_yes", "target_steps", 1), "moat_exits_per_moat_body_hour": ("moat_exits", "moat_ticks", HZ * 3600),
         "room_passes_per_visit": ("room_passes", "room_visits", 1)}


def body_counts(run):
    from ladder import visits, zone
    from landings import telemetry
    D = telemetry(run)
    if D is None:
        return []
    T, n = D["level"].shape
    steps = rows(Path(run) / "body" / "steps.jsonl")
    out = []
    for i in range(n):
        st = [s for s in steps if s["body"] == i and s.get("target") and s.get("end", T) < T]
        gr = [s for s in st if (s.get("grade") or {}).get("worked")]
        water = moat({k: v[:, i:i + 1] for k, v in D.items()}, max(1, int(np.ceil(T / WIN))))
        hp, act = D["health"][:, i].astype(int), D["action"][:, i].astype(np.int64)
        deaths = list(np.flatnonzero((hp[:-1] >= 0x100) & (hp[1:] < 0x100) & (act[1:] != 0)) + 1)
        V = visits(zone(D["level"][:, i], D["pos"][:, i], act, ROOM), deaths, 2)
        out.append({"body": i, "ticks": T, "target_steps": len(st), "target_graded": len(gr), "target_yes": sum(s["grade"]["worked"] == "yes" for s in gr),
                    "target_ungraded": len(st) - len(gr), "moat_ticks": sum(w["moat_ticks"] for w in water), "moat_exits": sum(w["moat_exits"] for w in water),
                    "room_visits": len(V), "room_passes": sum(why == "pass" for _, _, why in V)})
    return out


def clustered(out, draws=10000, seed=0):
    rng, rates, samples = np.random.default_rng(seed), {}, {}
    for arm_name, arm_data in out.items():
        b = arm_data.get("bodies", [])
        if not b:
            continue
        ix = rng.integers(0, len(b), size=(draws, len(b)))
        rates[arm_name], samples[arm_name] = {}, {}
        for name, (num, den, scale) in RATES.items():
            x, d = np.array([r[num] for r in b]), np.array([r[den] for r in b])
            ds = d[ix].sum(1)
            z = np.divide(x[ix].sum(1) * scale, ds, out=np.full(draws, np.nan), where=ds > 0)
            valid = z[np.isfinite(z)]
            rates[arm_name][name] = {"numerator": int(x.sum()), "denominator": int(d.sum()), "scale": scale,
                                     "rate": float(x.sum() * scale / d.sum()) if d.sum() else None,
                                     "ci95": np.quantile(valid, [.025, .975]).tolist() if len(valid) else None, "valid_draws": len(valid)}
            samples[arm_name][name] = z
    contrasts = {}
    if "learn" in rates:
        for ref in rates:
            if ref == "learn":
                continue
            contrasts[ref] = {}
            for name in RATES:
                a, b = rates["learn"][name]["rate"], rates[ref][name]["rate"]
                z = samples["learn"][name] - samples[ref][name]
                valid = z[np.isfinite(z)]
                contrasts[ref][name] = {"learn_minus_reference": a - b if a is not None and b is not None else None,
                                         "ci95": np.quantile(valid, [.025, .975]).tolist() if len(valid) else None, "valid_draws": len(valid)}
    return {"unit": "body", "method": "independent body resampling, ratios of summed counts and exposure", "draws": draws, "seed": seed,
            "rates": rates, "learn_contrasts": contrasts, "missing_grades": "target_yes_per_all_steps treats ungraded steps as not confirmed; it does not label them failures"}


def room(run, n_win):
    try:
        from ladder import visits, zone
        from landings import telemetry
        D = telemetry(run)
    except Exception as e:
        return {"error": repr(e)[:200]}
    if D is None:
        return {"error": "no telemetry"}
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
    return {"visits": vis.tolist(), "passes": pas.tolist(), "ticks": int(T), "bodies": int(m), "moat": moat(D, n_win)}


def pointer(b, mins, T):
    checks = [r for r in rows(b / "learn.jsonl") if r.get("kind") == "point"]
    out = []
    for k in range(max(1, int(np.ceil(T / PWIN)))):
        lo, hi = k * PWIN, (k + 1) * PWIN
        ck = [c for c in checks if lo + 10 < c["t"] <= hi + 10]
        c = ck[-1] if ck else {}
        mm = [r for r in mins if lo < int(r.get("tick", 0)) <= hi]
        ticks = sum(r.get("ticks", 0) for r in mm)
        out.append({"window": k, "minutes": [lo / 600, min(hi, T) / 600], **{x: c.get(x) for x in ("n", "train_things", "steps", "hit_live", "hit_base", "hit_blind", "gain", "gain_p5", "pass", "open", "thr", "precision_at_thr", "coverage_at_thr", "by_k")},
                    "steer_share": round(sum(r.get("steer_ticks", 0) for r in mm) / ticks, 4) if ticks else None, "steer_exec_share": round(sum(r.get("steer_exec", 0) for r in mm) / ticks, 4) if ticks else None, "target_share": round(sum(r.get("target_ticks", 0) for r in mm) / ticks, 4) if ticks else None,
                    "replans": sum(r.get("replans", 0) for r in mm), "steer_decisions": sum(r.get("steer_decisions", 0) for r in mm), "pw": mm[-1].get("pw") if mm else None})
    return out


def arm(run, log):
    run = Path(run)
    b = run / "body"
    checks = [r for r in rows(b / "learn.jsonl") if r.get("kind") == "check"]
    steps = rows(b / "steps.jsonl")
    fades = rows(b / "fades.jsonl")
    meter = rows(b / "meter.jsonl")
    mins = [r for r in rows(log) if "minutes" in r]
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    T = max([int(r.get("tick", 0)) for r in mins] + [int(meta.get("ticks", 0)), 1])
    n_win = max(1, int(np.ceil(T / WIN)))
    top = [kk for kk, _ in collections.Counter(kind(s["do"]) for s in steps).most_common(6)]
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
        wk = [r["th_weekly"] for r in mins if r.get("th_weekly") is not None and int(r.get("tick", 0)) <= hi]
        wk0 = [r["th_weekly"] for r in mins if r.get("th_weekly") is not None and int(r.get("tick", 0)) <= lo]
        tg = share([s for s in st if s.get("target")])
        W.append({"done_target": tg["done_share"], "graded_target": tg["graded"], "by_kind": {kk: share([s for s in st if kind(s["do"]) == kk]) for kk in top},
                  "points": (wk[-1] - (wk0[-1] if wk0 else wk[0])) if wk else None, "window": k, "minutes": [lo / 600, min(hi, T) / 600], "steps_graded": len(gr), "worked_yes": round(sum(s["grade"]["worked"] == "yes" for s in gr) / len(gr), 3) if gr else None,
                  "worked_partly": round(sum(s["grade"]["worked"] == "partly" for s in gr) / len(gr), 3) if gr else None, "own_died": sum(s.get("own") == "died" for s in st),
                  "own_arrival": sum(s.get("own") == "arrival" for s in st), "deaths": deaths, "alive_body_min": round(am, 1), "deaths_per_min": round(deaths / am, 4) if am else None,
                  "decisions": dec, "experiment_share": round(xp / dec, 3) if dec else None, **{k2: c.get(k2) for k2 in ("q_auc_ctrl", "q_auc_base", "c_auc_ctrl", "c_auc_base", "r_auc_ctrl", "r_auc_base", "q_n", "q_pos", "q_neg", "gate", "w", "held_xp")}})
    rm = room(run, n_win)
    if "visits" in rm:
        for k, w in enumerate(W):
            w["room_visits"], w["room_passes"] = rm["visits"][k], rm["passes"][k]
            w["room_passes_per_visit"] = round(rm["passes"][k] / rm["visits"][k], 4) if rm["visits"][k] else None
            w |= rm["moat"][k]
    w0 = next((r["weekly"] for r in meter if r.get("start")), None)
    wl = [r["weekly"] for r in meter if r.get("weekly") is not None]
    gall = [s for s in steps if (s.get("grade") or {}).get("worked")]
    nb = rm.get("bodies") or 8
    tot = {"ticks": T, "body_hours": round(T * nb / 36000, 2), "steps": len(steps), "graded": len(gall), "worked_yes": round(sum(s["grade"]["worked"] == "yes" for s in gall) / len(gall), 3) if gall else None,
           "done_target": share([s for s in steps if s.get("target")]), "by_kind": {kk: share([s for s in steps if kind(s["do"]) == kk]) for kk in top},
           "points": (wl[-1] - w0) if wl and w0 is not None else None, "meter": [w0, wl[-1] if wl else None], "room": rm if "error" in rm else {"visits": int(sum(rm["visits"])), "passes": int(sum(rm["passes"]))}}
    if "moat" in rm:
        h, e = sum(x["moat_body_hours"] for x in rm["moat"]), sum(x["moat_exits"] for x in rm["moat"])
        tot["moat"] = {"moat_body_hours": round(h, 3), "exits": e, "exits_per_moat_body_hour": round(e / h, 1) if h else None}
    return {"windows": W, "point": pointer(b, mins, T), "kinds": kinds(steps)[:12], "totals": tot}


def plot(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 3, figsize=(15, 12))
    panels = [("q_auc_ctrl", "Q within-state AUC (held-out experiments)", "windows"), ("hit_live", "pointer: held-out hit within 32 px (5 min)", "point"),
              ("steer_share", "share of ticks steered by the pointer (5 min)", "point"), ("worked_yes", "Terra: share of graded steps done", "windows"),
              ("done_target", "Terra: done share of steps with a target", "windows"), ("moat_exits_per_moat_body_hour", "moat exits per moat body-hour (evaluator)", "windows"),
              ("room_passes_per_visit", "castle -> painting room passes per visit (evaluator)", "windows"), ("deaths_per_min", "deaths per body-minute alive", "windows"),
              ("moat_median_s_to_exit", "median s to exit the moat (evaluator)", "windows")]
    for a, (k, title, src) in zip(ax.flat, panels):
        for name, color in (("parent", "#555555"), ("middle", "#2ca02c"), ("learn", "#1f77b4"), ("twin", "#d62728"), ("parent_off", "#8c564b"), ("learn_off", "#9467bd")):
            if name not in out:
                continue
            W = out[name].get(src) or []
            x = [w["minutes"][1] for w in W]
            a.plot(x, [w.get(k) if w.get(k) is not None else np.nan for w in W], "o-", color=color, label=name)
            for k2, lab in ((k.replace("ctrl", "base"), " shuffled head"),) if k.endswith("_ctrl") else (("hit_base", " label-shuffled"), ("hit_blind", " phrase-shuffled")) if k == "hit_live" else ():
                a.plot(x, [w.get(k2) if w.get(k2) is not None else np.nan for w in W], "x:", color=color, alpha=0.6, label=name + lab)
        a.set_title(title, fontsize=10)
        a.set_xlabel("game minutes")
        a.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    p = argparse.ArgumentParser(description="the D025/D026 runs: curves per arm and 15-min window, the pointer per 5-min window (the agent's own logs; the painting-room passes come from telemetry and are evaluation only)")
    p.add_argument("stamp", help="the launch directory holding learn/, twin/, learn.log and twin.log; or a curves .json with --plot-only")
    p.add_argument("--out", required=True)
    p.add_argument("--arms", nargs="+", default=["learn", "twin"])
    p.add_argument("--clustered", action="store_true")
    p.add_argument("--plot-only", type=int, default=0, help="draw the chart from an existing curves json (run with a python that has matplotlib)")
    a = p.parse_args()
    if a.plot_only:
        plot(json.loads(Path(a.stamp).read_text()), Path(a.out))
        return
    s = Path(a.stamp)
    missing = [name for name in a.arms if not (s / name).is_dir()]
    if missing:
        p.error("missing requested arms: " + ", ".join(missing))
    out = {name: arm(s / name, s / f"{name}.log") for name in a.arms}
    if a.clustered:
        for name, r in out.items():
            r["bodies"] = body_counts(s / name)
            if not r["bodies"] or not all(b["ticks"] > 0 for b in r["bodies"]):
                p.error("missing body evidence for requested arm: " + name)
        contrasts = Path(a.out).with_name(Path(a.out).stem + "_contrasts.json")
        contrasts.write_text(json.dumps(clustered(out), indent=1))
    Path(a.out).write_text(json.dumps(out, indent=1))
    try:
        plot(out, Path(a.out).with_suffix(".png"))
    except ImportError:
        pass
    for name, r in out.items():
        print(name, json.dumps(r["totals"]))
        for w in r["windows"]:
            print(" ", json.dumps({k: v for k, v in w.items() if v is not None}))
        for w in r["point"]:
            print("  point", json.dumps({k: v for k, v in w.items() if v is not None}))


if __name__ == "__main__":
    main()
