import argparse
import collections
import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT, B, R, HOLD, MIN_OPP = Path("/home/yezus/agent"), 2000, 300.0, 5, 20
SCHEMA = ("goal set (runs/s5/goals/<name>.json, frozen in runs/s5/ONE_LEARNER_SPEC.md and runs/s5/goals/GOALS.md): {name, deadline_ticks <= 600, exemplars: [{run, body, tick, note}] (>= 3), temporal: [{run, body, tick0, tick1}], "
          "primary, predicate: {kind: region|level_change|height|counter, ...}, missing}. Predicates (evaluator-only): region/height {level, x_max, y_min, y_range, center_xz + radius (+ min_radius), segment_xz + max_dist, box_xz, "
          "supported, not_knockback, min_health, start}; level_change {from, to}; counter {field coins, source hud, delta} scored from the run's own HUD reader (store hud column). A trial is an opportunity when its start "
          "condition holds and the predicate does not already hold at the command tick. The lag protocol (H2) needs no set: target = the body's own frame L ticks back; success = same level (the recorder has no area) "
          "and within 300 u for 0.5 s.")


def jl(p):
    out = []
    if Path(p).exists():
        for line in open(p, errors="replace"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def telemetry(run):
    zs = []
    for f in sorted((Path(run) / "telem").glob("t*.npz")):
        try:
            z = np.load(f)
            zs.append((int(f.stem[1:]), {k: z[k] for k in z.files}))
        except Exception:
            continue
    if not zs:
        raise SystemExit(f"no telemetry in {run}/telem")
    T, n = zs[-1][0] + len(zs[-1][1]["level"]), zs[0][1]["level"].shape[1]
    D = {"level": np.full((T, n), -1, np.int16), "pos": np.full((T, n, 3), np.nan, np.float32), "health": np.zeros((T, n), np.int16), "action": np.zeros((T, n), np.uint32), "stars": np.zeros((T, n), np.int16)}
    for t0, z in zs:
        for k in D:
            if k in z:
                D[k][t0:t0 + len(z["level"])] = z[k]
    s = Path(run) / "store"
    if ((s / "hud.bin").exists() or (s / "count.bin").exists()) and (s / "tick.bin").exists():
        tk = np.fromfile(s / "tick.bin", np.int64).reshape(-1, n)
        c = np.fromfile(s / "hud.bin", np.int16).reshape(-1, n, 4)[..., 2] if (s / "hud.bin").exists() else np.fromfile(s / "count.bin", np.int16).reshape(-1, n, 4)[..., 0]
        D["coins"] = np.full((T, n), -1, np.int64)
        for j in range(n):
            m = (tk[:len(c), j] >= 0) & (tk[:len(c), j] < T)
            D["coins"][tk[:len(c)][m, j], j] = c[m, j]
    D["alive"] = D["health"] >= 0x100
    D["dead0"] = ~D["alive"] & (D["action"] != 0) & np.r_[np.zeros((1, n), bool), D["alive"][:-1]]
    D["T"], D["n"] = T, n
    return D


def held(ok, k):
    if k <= 1:
        return ok
    c = np.r_[0, np.cumsum(ok)]
    out = np.zeros_like(ok)
    out[:len(ok) - k + 1] = c[k:] - c[:-k] == k
    return out


def lag_truth(c, D):
    t = c.get("target") or c.get("ref") or {}
    b, tg = t.get("body"), t.get("tick")
    if b is None or tg is None or not 0 <= tg < D["T"] or D["level"][tg, b] < 0 or not np.isfinite(D["pos"][tg, b]).all():
        return None
    return int(D["level"][tg, b]), D["pos"][tg, b].astype(float)


def sat_lag(D, b, w, goal):
    gl, g = goal
    return (D["level"][w, b] == gl) & (np.nan_to_num(np.linalg.norm(D["pos"][w, b] - g, axis=-1), nan=np.inf) <= R)


def seg(x, z, a, b):
    (ax, az), (bx, bz) = a, b
    dx, dz = bx - ax, bz - az
    u = np.clip(((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz), 0, 1)
    return np.hypot(x - ax - u * dx, z - az - u * dz)


def place(D, b, w, p):
    lv, pos, act = D["level"][w, b], np.nan_to_num(D["pos"][w, b], nan=1e9), D["action"][w, b].astype(np.int64)
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    ok = lv == p["level"]
    if "x_max" in p:
        ok &= x <= p["x_max"]
    if "y_min" in p:
        ok &= y >= p["y_min"]
    if "y_range" in p:
        ok &= (y >= p["y_range"][0]) & (y <= p["y_range"][1])
    if "center_xz" in p:
        r = np.hypot(x - p["center_xz"][0], z - p["center_xz"][1])
        ok &= (r <= p["radius"]) & (r >= p.get("min_radius", 0.0))
    if "segment_xz" in p:
        ok &= seg(x, z, *p["segment_xz"]) <= p["max_dist"]
    if "box_xz" in p:
        (x0, z0), (x1, z1) = p["box_xz"]
        ok &= (x >= x0) & (x <= x1) & (z >= z0) & (z <= z1)
    if p.get("supported"):
        ok &= np.isin(act & 0x1C0, (0x000, 0x040, 0x140))
    if p.get("not_knockback"):
        ok &= (act & 0x20000) == 0
    if "min_health" in p:
        ok &= D["health"][w, b] >= p["min_health"]
    return ok


def coins(D, b, t):
    v = D["coins"][max(0, t[0]):t[1] + 1, b] if "coins" in D else np.zeros(0, np.int64)
    v = v[v >= 0]
    return int(np.bincount(v).argmax()) if len(v) else None


def sat_set(D, b, w, t0, p):
    k = p["kind"]
    if k in ("region", "height"):
        return place(D, b, w, p)
    if k == "level_change":
        return D["level"][w, b] == p["to"]
    if k == "counter":
        c0 = coins(D, b, (t0 - 5, t0))
        got = [coins(D, b, (t, t + 5)) for t in range(w.start, w.stop)]
        return np.array([c0 is not None and c is not None and c - c0 >= p.get("delta", 1) for c in got])
    raise ValueError(f"unknown predicate {p}")


def start(D, b, t0, p):
    if p["kind"] == "level_change":
        return int(D["level"][t0, b]) == p["from"]
    if p["kind"] == "counter":
        return coins(D, b, (t0 - 5, t0)) is not None
    if int(D["level"][t0, b]) != p["level"]:
        return False
    s, (x, y, z), act = p.get("start", ""), D["pos"][t0, b].astype(float), int(D["action"][t0, b])
    if "in the pit" in s:
        return y < 150 and np.hypot(x - p["center_xz"][0], z - p["center_xz"][1]) <= p["radius"]
    if s.startswith("swimming"):
        return (act & 0x1C0) == 0x0C0 and y < p["y_range"][0]
    if s.startswith("a health-wedge decrease"):
        hp = D["health"][max(0, t0 - 30):t0 + 1, b] >> 8
        return bool((np.diff(hp) < 0).any()) and np.hypot(x - p["center_xz"][0], z - p["center_xz"][1]) <= p["min_radius"]
    return True


def trials(run, mode, sets, D):
    rows, ends = jl(Path(run) / "goals.jsonl"), collections.defaultdict(list)
    for r in rows:
        if r["kind"] == "end":
            ends[r["body"]].append(r)
    out = []
    for c in (r for r in rows if r["kind"] == "command"):
        b, t0, dl = int(c["body"]), int(c["tick"]), int(c["deadline"])
        e = next((x for x in ends[b] if x["tick"] >= t0 and x["goal"] == c["goal"]), None)
        if mode == "lag":
            if not isinstance(c.get("ref"), dict) or "lag" not in c["ref"]:
                continue
            key, goal, p = f"lag{c['ref']['lag']}", lag_truth(c, D), None
        else:
            key = c.get("name") or c["goal"]
            if key not in sets:
                continue
            goal, p = True, sets[key]["predicate"]
        rec = {"run": str(run), "body": b, "tick": t0, "deadline": dl, "goal": key, "shown": c.get("shown", c["goal"]), "source": c.get("source"), "end": e["why"] if e else None, "end_tick": e["tick"] if e else None,
               "target": c.get("target") or (c["ref"] if isinstance(c.get("ref"), dict) else None)}
        if goal is None or t0 + dl >= D["T"] or D["level"][t0, b] < 0:
            out.append(rec | {"out": "unscorable"})
            continue
        w = slice(t0, t0 + dl + 1)
        ok = held(sat_lag(D, b, w, goal) if mode == "lag" else sat_set(D, b, w, t0, p), HOLD if mode == "lag" else 1)
        dd = np.flatnonzero(D["dead0"][t0 + 1:t0 + dl + 1, b]) + 1
        hit = np.flatnonzero(ok[1:]) + 1
        first = bool(len(hit) and (not len(dd) or hit[0] < dd[0]))
        rec |= {"initially": bool(ok[0]), "in_scope": p is None or start(D, b, t0, p), "success": first, "unconditional": bool(len(hit)), "shortcut": bool(len(hit)) and not first,
                "ticks": int(hit[0]) if first else None, "death": bool(len(dd)), "reached_claim": rec["end"] == "reached"}
        rec["out"] = "initially" if rec["initially"] else "opportunity" if rec["in_scope"] else "out_of_scope"
        out.append(rec)
    return out


def rates(ts, bodies, keys, field):
    out = {}
    for k in keys:
        num = np.array([sum(t[field] for t in ts if t["goal"] == k and t["body"] == b and t["out"] == "opportunity") for b in bodies], float)
        den = np.array([sum(1 for t in ts if t["goal"] == k and t["body"] == b and t["out"] == "opportunity") for b in bodies], float)
        out[k] = (num, den)
    return out


def macro(r, idx, keys):
    v = [r[k][0][idx].sum() / r[k][1][idx].sum() for k in keys if r[k][1][idx].sum() > 0]
    return float(np.mean(v)) if v else np.nan


def compare(a, c, keys, n, rng):
    idx = rng.integers(0, n, (B, n))
    d = np.array([macro(a, i, keys) - macro(c, i, keys) for i in idx])
    d = d[np.isfinite(d)]
    full = macro(a, np.arange(n), keys) - macro(c, np.arange(n), keys)
    return {"delta": round(full, 4) if np.isfinite(full) else None, "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)] if len(d) else None}


def minute(run):
    L = [r for r in jl(Path(run) / "log.jsonl") if "ftp_p99" in r]
    if not L:
        return {}
    last = L[-1]
    return {"minutes": last["minutes"], "ftp_p99_max": max(r["ftp_p99"] for r in L), "ftp_p99_median": float(np.median([r["ftp_p99"] for r in L])), "deadline_misses": sum(r.get("misses", 0) for r in L),
            "timed_ticks": sum(r.get("timed", 0) for r in L), "rt_latency_p99_max": max([r["rt_latency_p99"] for r in L if "rt_latency_p99" in r], default=None),
            "late_decisions": last.get("late_decisions"), "peak_vram_gb": max(r.get("vram_gb", 0) for r in L), "updates": last.get("updates"), "replay_ratio": last.get("replay_ratio"),
            "commanded_share": float(np.mean([r.get("commanded", 0) for r in L])), "tps": float(np.median([r["tps"] for r in L]))}


def coverage(run):
    s = Path(run) / "store"
    if not (s / "meta.json").exists():
        return {}
    n = json.load(open(s / "meta.json"))["n"]
    out = {}
    if (s / "hud.bin").exists():
        hud = np.fromfile(s / "hud.bin", np.int16).reshape(-1, n, 4)
        out |= {f"hud_{k}_known": round(float((hud[..., j] >= 0).mean()), 4) for j, k in enumerate(("band", "lives", "coins", "stars"))} | {"rows": len(hud), "body_hours": round(len(hud) * n / 36000, 3)}
    if (s / "ack.bin").exists():
        from couch.agent.play import ACK
        ack = np.fromfile(s / "ack.bin", ACK)
        out |= {"ack_ok": round(float(ack["ok"].mean()), 4), "ack_late": round(float(ack["late"].mean()), 4), "frame_to_pad_p99_ms": round(float(np.percentile((ack["act_ns"] - ack["obs_ns"]) / 1e6, 99)), 2)}
    return out


def discrimination(run, ckpt, module, chunks, seed, device):
    from couch.agent.motor import THUMB, unjpeg
    s = Path(run) / "store"
    n = json.load(open(s / "meta.json"))["n"]
    factors = json.load(open(s / "meta.json"))["factors"]
    mod = importlib.import_module(module)
    agent = mod.load(ckpt, n=chunks, factors=factors, device=device)
    if not hasattr(agent, "chunk_loss"):
        return {"discrimination": None, "why": f"{module} has no chunk_loss"}
    import torch
    rows = np.fromfile(s / "flag.bin", np.uint8).reshape(-1, n)
    tok = np.memmap(s / "tok.bin", np.int8, "r", shape=(len(rows), n, 15, 20, 64))
    pad = np.fromfile(s / "pad.bin", np.int8).reshape(len(rows), n, -1)
    ix = np.fromfile(s / "thumb.bin", np.int64).reshape(len(rows), n, 2) if (s / "thumb.bin").exists() else None
    blob = np.memmap(s / "thumb.dat", np.uint8, "r") if ix is not None else None
    hud = np.fromfile(s / "hud.bin", np.int16).reshape(len(rows), n, 4) if (s / "hud.bin").exists() else np.zeros((len(rows), n, 4), np.int16)
    rng, T = np.random.default_rng(seed), 20
    ok = [(t, b) for t, b in zip(rng.integers(0, len(rows) - T, 20 * chunks), rng.integers(0, n, 20 * chunks)) if not (rows[t + 1:t + T, b] & 7).any()][:chunks]
    if len(ok) < 8:
        return {"discrimination": None, "why": "fewer than 8 uncut chunks"}
    g = lambda x: torch.as_tensor(np.stack([x[t:t + T, b] for t, b in ok]), device=device)
    tk, hd, pd = g(tok), g(hud), g(pad).long()
    blank = np.zeros((*THUMB, 3), np.uint8)
    pic = lambda t, b: (unjpeg(blob, ix[t, b]) if ix is not None else None)
    th = torch.as_tensor(np.stack([np.stack([x if x is not None else blank for x in (pic(t + k, b) for k in range(T))]) for t, b in ok]), device=device)
    real = agent.chunk_loss(tk, th, hd, pd).float().cpu().numpy()
    shuf = agent.chunk_loss(tk, th, hd, pd[torch.as_tensor(np.roll(np.arange(len(ok)), 1))]).float().cpu().numpy()
    win = (real < shuf).astype(float)
    bs = [win[rng.integers(0, len(win), len(win))].mean() for _ in range(B)]
    return {"discrimination": round(float(win.mean()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)], "chunks": len(ok)}


def contact(run, ts, sets, path, k=4):
    from couch.agent.play import frame_at, sheet
    tiles = []
    for t in [x for x in ts if x["out"] == "opportunity" and x["success"]][:k] + [x for x in ts if x["out"] == "opportunity" and not x["success"]][:k]:
        tag, g = f"{t['goal']} b{t['body']} {'OK' if t['success'] else 'no'}", t.get("target") or {}
        tiles.append((f"GOAL {t['goal']}", frame_at(g.get("run", run) if "body" in g and "run" in g and Path(g["run"]).exists() else run, g["body"], g["tick"], 10)[0] if "body" in g and "tick" in g else None))
        for at in (t["tick"], t["tick"] + t["deadline"] // 2, t["tick"] + (t["ticks"] or t["deadline"])):
            tiles.append((f"{tag} +{(at - t['tick']) / 10:.0f}s", frame_at(run, t["body"], at, 10)[0]))
    im = sheet(tiles, 4)
    if im is not None:
        cv2.imwrite(str(path), np.ascontiguousarray(im[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        return str(path)


def cmd_plan(a):
    rng, out, n, T = np.random.default_rng(a.seed), [], a.envs, int(a.minutes * 600)
    lags = [int(round(float(x) * 10)) for x in a.lags.split(",")]
    sets = {s["name"]: s for s in load_sets(a.sets)} if a.mode == "sets" else {}
    names = sorted(sets)
    who = [b for b in range(n) if a.bodies == "all" or (a.bodies == "even" and b % 2 == 0) or (a.bodies == "odd" and b % 2 == 1)]
    for b in who:
        t, j = 10 * (int(rng.integers(max(lags) // 10 + 1, max(lags) // 10 + 6)) if a.mode == "lag" else int(rng.integers(5, 30))), int(rng.integers(0, 10 ** 6))
        while True:
            if a.mode == "lag":
                L = lags[j % len(lags)]
                other = int((b + 1 + rng.integers(0, n - 1)) % n) if a.shuffle else b
                c = {"tick": t, "body": b, "goal": {"lag": L, "of": other}, "deadline": 2 * L, "name": f"lag{L}", "target": {"body": b, "tick": t - L}, "source": "schedule", "trial": f"{b}:{t}"}
                dl = 2 * L
            else:
                k = names[j % len(names)]
                shown = names[(j + 1 + int(rng.integers(0, len(names) - 1))) % len(names)] if a.shuffle and len(names) > 1 else k
                dl = int(sets[k]["deadline_ticks"])
                c = {"tick": t, "body": b, "goal": shown, "deadline": dl, "name": k, "shown": shown, "source": "schedule", "trial": f"{b}:{t}"}
            if t + dl >= T:
                break
            out.append(c)
            t, j = t + 10 * ((dl + a.gap + 9) // 10), j + 1
    out.sort(key=lambda c: c["tick"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(c) + "\n" for c in out))
    per = collections.Counter(c["name"] for c in out)
    return {"cmd": "plan", "commands": len(out), "per_goal": dict(per), "out": a.out}, f"wrote {len(out)} commands to {a.out}: {dict(per)}\nlaunch: copy it to <eval run>/commands.jsonl, then scripts/drive.py --run <eval run> --envs {n} --seed <held-out> --minutes {a.minutes:g} --learner <ckpt> --frozen 1 --share 1 --point {0 if a.bodies == 'all' else 1} --gpus 0 --device cuda:0" + (" --goal-sets " + a.sets if a.mode == "sets" else "")


def load_sets(spec):
    out = []
    for x in [x for x in spec.split(",") if x]:
        for p in (sorted(Path(x).glob("*.json")) if Path(x).is_dir() else [Path(x)]):
            s = json.loads(p.read_text())
            if isinstance(s, dict) and "predicate" in s and "exemplars" in s:
                out.append(s)
    return out


def exemplars(sets):
    cache, out = {}, {}
    for k, g in sets.items():
        p, rows = g["predicate"], []
        for e in g["exemplars"] + [{"run": c["run"], "body": c["body"], "tick": c["tick1"], "clip": c["tick0"]} for c in g.get("temporal", [])]:
            try:
                D = cache.setdefault(e["run"], telemetry(ROOT / e["run"]))
            except SystemExit:
                rows.append(e | {"fires": None})
                continue
            t, b = int(e["tick"]), int(e["body"])
            t0 = int(e.get("clip", t - 10))
            fire = bool(sat_set(D, b, slice(t, t + 1), max(t0, 0), p)[0]) if p["kind"] != "level_change" else int(D["level"][t, b]) == p["to"]
            near = bool(sat_set(D, b, slice(max(t - 10, 0), t + 11), max(t0, 0), p).any()) if p["kind"] != "level_change" else fire
            rows.append({"run": e["run"], "body": b, "tick": t, "fires": fire, "within_1s": near} | ({"clip_start_holds": bool(sat_set(D, b, slice(t0, t0 + 1), max(t0 - 10, 0), p)[0]) if p["kind"] != "level_change" else int(D["level"][t0, b]) == p["to"]} if "clip" in e else {}))
        out[k] = {"fires": sum(bool(r["fires"]) for r in rows), "of": len(rows), "rejected": [r for r in rows if r["fires"] is False]}
    return out


def cmd_score(a):
    sets = {s["name"]: s for s in load_sets(a.sets)} if a.mode == "sets" else {}
    runs = [(x.split("=", 1)[0], Path(x.split("=", 1)[1])) for x in a.run]
    T, rng, res = {}, np.random.default_rng(a.seed), {"cmd": "score", "mode": a.mode, "args": vars(a) | {"func": None}, "arms": {}, "comparisons": {}, "flags": []}
    for label, run in runs:
        D = telemetry(run)
        ts = trials(run, a.mode, sets, D)
        T[label] = (ts, D["n"])
        keys = sorted({t["goal"] for t in ts})
        per = {}
        for k in keys:
            g = [t for t in ts if t["goal"] == k]
            opp = [t for t in g if t["out"] == "opportunity"]
            s = [t for t in opp if t["success"]]
            per[k] = {"opportunities": len(opp), "bodies": len({t["body"] for t in opp}), "success": len(s), "rate": round(len(s) / len(opp), 4) if opp else None,
                      "unconditional": sum(t["unconditional"] for t in opp), "rate_unconditional": round(sum(t["unconditional"] for t in opp) / len(opp), 4) if opp else None,
                      "death_shortcuts": sum(t["shortcut"] for t in opp), "died": sum(t["death"] for t in opp),
                      "initially_satisfied_excluded": sum(t["out"] == "initially" for t in g), "out_of_scope": sum(t["out"] == "out_of_scope" for t in g),
                      "unscorable": sum(t["out"] == "unscorable" for t in g), "arrival_ticks_median": float(np.median([t["ticks"] for t in s])) if s else None,
                      "reached_claims": sum(t["reached_claim"] for t in g), "reached_claims_true": sum(t["reached_claim"] and t["success"] for t in g),
                      "primary": bool(sets[k].get("primary", True)) if k in sets else True}
            if per[k]["primary"] and per[k]["opportunities"] < MIN_OPP:
                res["flags"].append(f"underexposed: {label} {k} has {per[k]['opportunities']} opportunities (< {MIN_OPP})")
        rr = rates(ts, range(D["n"]), keys, "success")
        res["arms"][label] = {"goals": per, "macro": round(macro(rr, np.arange(D["n"]), keys), 4) if keys else None, "macro_primary": round(macro(rr, np.arange(D["n"]), [k for k in keys if per[k]["primary"]]), 4) if keys else None,
                              "run": minute(run) | coverage(run), "trials": len(ts)}
        if a.sheets:
            Path(a.sheets).mkdir(parents=True, exist_ok=True)
            res["arms"][label]["sheet"] = contact(run, ts, sets, Path(a.sheets) / f"{label.replace(':', '_')}.jpg")
        if a.ckpt and label in a.ckpt_for.split(","):
            res["arms"][label]["discrimination"] = discrimination(run, a.ckpt, a.module, a.chunks, a.seed, a.device)
    if sets:
        res["exemplar_check"] = exemplars(sets)
    if a.candidate:
        ts_a, n = T[a.candidate]
        for c in [x for x in a.controls.split(",") if x]:
            ts_c, nc = T[c]
            if nc != n:
                res["flags"].append(f"{c}: {nc} bodies vs {n}; not paired")
                continue
            keys = sorted({t["goal"] for t in ts_a} & {t["goal"] for t in ts_c})
            prim = [k for k in keys if res["arms"][a.candidate]["goals"][k]["primary"]]
            ra, rc = rates(ts_a, range(n), keys, "success"), rates(ts_c, range(n), keys, "success")
            rb, rcb = rates(ts_a, range(n), keys, "unconditional"), rates(ts_c, range(n), keys, "unconditional")
            kept = [k for k in keys if res["arms"][c]["goals"][k]["success"] >= 5 and (res["arms"][c]["goals"][k]["rate"] or 0) >= 0.1]
            res["comparisons"][f"{a.candidate} vs {c}"] = {"macro": compare(ra, rc, prim, n, rng), "macro_unconditional": compare(rb, rcb, prim, n, rng),
                                                           "retention": compare(ra, rc, kept, n, rng) | {"goals": kept, "rule": "goals the control solved >= 5 times at rate >= 0.1"}}
    txt = [f"{label}: macro {v['macro']} primary {v['macro_primary']} trials {v['trials']} " + " ".join(f"{k}={g['success']}/{g['opportunities']}" for k, g in v["goals"].items()) for label, v in res["arms"].items()]
    txt += [f"{k}: {json.dumps(v)}" for k, v in res["comparisons"].items()] + res["flags"]
    return res, "\n".join(txt)


def cmd_example(a):
    run, body = Path(a.from_run), a.body
    eps = sorted((run / "episodes").glob(f"e{body:02d}_*.npz"))
    z = np.load(eps[0])
    ticks = z["film_tick"] if len(z["film_tick"]) else z["tick"]
    pick = [int(ticks[j]) for j in np.linspace(len(ticks) // 4, len(ticks) - 1, 3).astype(int)]
    rel = str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run)
    s = {"name": a.name, "deadline_ticks": 300, "exemplars": [{"run": rel, "body": body, "tick": t, "note": "format example, chosen by tick spacing, not by the thinker"} for t in pick],
         "temporal": [], "primary": False, "predicate": {"kind": "region", "level": a.level, "center": [0.0, 0.0, 0.0], "radius": 1500.0, "dims": "xz", "hold_ticks": 5},
         "missing": "format example only: exemplars spaced by tick on one body, predicate centre not set by an evaluator (do not score)"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(s, indent=1))
    return {"cmd": "example", "out": a.out}, f"wrote {a.out}"


def main(argv=None):
    ap = argparse.ArgumentParser(description="frozen-checkpoint goal readout (telemetry scoring only, never feeds training)", epilog=SCHEMA)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plan", help="write a fixed goal schedule (commands.jsonl) for an eval run (thinker off, or the scheduled half with --bodies even)")
    p.add_argument("--mode", choices=("lag", "sets"), default="lag")
    p.add_argument("--envs", type=int, default=32)
    p.add_argument("--minutes", type=float, default=30.0)
    p.add_argument("--lags", default="1,2,5", help="seconds back (H2 first phase 1,2,5; then 5,10,15)")
    p.add_argument("--sets", default=str(ROOT / "runs/s5/goals"))
    p.add_argument("--gap", type=int, default=20, help="uncommanded ticks between trials")
    p.add_argument("--shuffle", type=int, default=0, help="1: the goal-shuffled control (lag: another body's frame at the same lag; sets: another set's exemplar), scored against the intended target")
    p.add_argument("--bodies", default="all", choices=("all", "even", "odd"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_plan)
    p = sp.add_parser("score", help="score finished eval runs")
    p.add_argument("--run", action="append", required=True, help="LABEL=dir, e.g. cand:off=runs/x (repeat per arm and thinker mode)")
    p.add_argument("--mode", choices=("lag", "sets"), default="lag")
    p.add_argument("--sets", default=str(ROOT / "runs/s5/goals"))
    p.add_argument("--candidate", default="")
    p.add_argument("--controls", default="")
    p.add_argument("--ckpt", default="", help="checkpoint for the randomized-chunk outcome discrimination (its module needs chunk_loss)")
    p.add_argument("--ckpt-for", default="", help="labels whose store the discrimination reads")
    p.add_argument("--module", default="couch.agent.learn")
    p.add_argument("--chunks", type=int, default=256)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--sheets", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="")
    p.set_defaults(func=cmd_score)
    p = sp.add_parser("example", help="write a format example goal set from an existing film")
    p.add_argument("--from-run", required=True)
    p.add_argument("--body", type=int, default=0)
    p.add_argument("--level", type=int, default=16)
    p.add_argument("--name", default="example")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_example)
    a = ap.parse_args(argv)
    res, txt = a.func(a)
    print(txt)
    if getattr(a, "out", "") and a.cmd == "score":
        Path(a.out).write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return res


if __name__ == "__main__":
    main()
