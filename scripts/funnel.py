import argparse
import glob
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/home/yezus/agent/runs/rl/build")
from eval_score import stages

HZ, HOUR, TOKB = 10, 36000, 15 * 20 * 64
RUNS = "/home/yezus/agent/runs"
CHAIN = "/home/yezus/agent/runs/s4/chain.json"
MIN_EV = 20
STAKE, FENCE = np.array([260.0, 1920.0]), np.array([1957.0, 768.0, 4886.0])
GP, GP_LAND = 0x008008A9, 0x0080023C
BINS = (("gap0-3", 0, 3), ("gap4-7", 4, 7), ("gap8-12", 8, 12))
RAW = ("ground_raw.jsonl", "arrive_raw.jsonl", "ontop_raw.jsonl")
DEFS = {
    "body_h": "body-hours with known telemetry (36,000 ticks = 1 h)",
    "course": "share of known ticks in Bob-omb Battlefield (level 9)",
    "castle": "share of known ticks outside the course (castle, grounds, menus)",
    "entries": "telemetry course entries (start of a level-9 span)",
    "restart": "events.jsonl kind restart (own pause-menu exit started)",
    "retry": "events.jsonl kind retry",
    "rfail": "events.jsonl kind restart_failed",
    "reent_x": "median s from a course exit (telemetry, no death in the life) to the next entry",
    "reent_d": "median s from a course death (telemetry) to the next entry",
    "fence_own": "chain.jsonl advance of waypoint fence_at_ramp (own, grounder-verified)",
    "fence_tel": "telemetry fence arrivals: onsets of < 500 units (3D) of (1957, 768, 4886), after >= 10 s away",
    "first_fence": "lives with a telemetry fence arrival (the first one counts)",
    "ff900": "of those, the body is < 900 units of the stake at y > 650 within 60 s",
    "far_east": "share of course ticks at x >= 2500",
    "approach": "onsets of < 900 units of the stake at y > 650 after >= 10 s outside it",
    "zone_s": "s at < 900 units of the stake, y > 650",
    "post_s": "s at < 300 units of the stake, y > 650",
    "top_s": "s at < 100 units of the stake, y > 940",
    "visits": "post visits: spans of the zone_s region merged over gaps <= 3 s",
    "v300_s": "median s within 300 units (y > 650) per post visit",
    "low_exit": "post visits followed by y < 300 within 10 s of their end",
    "fire": "experiments.jsonl delay what=gap (a post-program firing), by gap bin",
    "gp": "ACT_GROUND_POUND onsets < 150 units of the stake at y > 900, binned by the gap of the body's last firing within 15 s (none = no firing)",
    "top_land": "ACT_GROUND_POUND_LAND onsets < 100 units of the stake at y > 940",
    "stars": "telemetry star count increments",
    "hit_t": "telemetry in-course hits: health wedge (hp >> 8) drops, excluding swimming ((action & 0x1C0) == 0xC0) in the prior 30 ticks and +-20 ticks of a level change",
    "death_t": "telemetry in-course deaths: health falls below 0x100 on the same level",
    "hit_s": "sensed hits (events.jsonl kind hit) at in-course ticks",
    "death_s": "sensed deaths (events.jsonl kind death) at in-course ticks",
    "per_ch": "x_ch columns are per course-hour, x_bh per body-hour",
    "precision": "sensed death true iff a telemetry in-course health < 0x100 in the 0-15 s before it; telemetry death recalled iff a sensed death within 15 s after it; sensed hit true iff a telemetry hit (hit_t) within +-10 ticks; hits in the swim mask are dropped on both sides; last 2 h, clipped to the current launch (log.jsonl start_tick) so events logged by earlier code are not scored against it",
}


def jl(path):
    out = []
    if Path(path).exists():
        for line in open(path):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def spans(m, gap=0):
    out = []
    for s, e in stages.spans(m):
        if out and s - out[-1][1] <= gap:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def win(m, lo, hi):
    c = np.vstack([np.zeros((1,) + m.shape[1:], int), np.cumsum(m, 0)])
    i = np.arange(len(m))
    return c[np.clip(i + hi + 1, 0, len(m))] - c[np.clip(i + lo, 0, len(m))]


def onset(m):
    return m & ~np.vstack([np.zeros((1,) + m.shape[1:], bool), m[:-1]])


def arms(run, n):
    run, out = Path(run), {"all": list(range(n))}
    if (run / "crl_arms.json").exists():
        out |= {f"crl:{k}": [int(b) for b in v if int(b) < n] for k, v in json.load(open(run / "crl_arms.json"))["envs"].items()}
    if (run / "s4_arms.json").exists():
        for k, v in json.load(open(run / "s4_arms.json")).items():
            on = sorted(int(b) for b in v if int(b) < n)
            out |= {f"{k}:on": on, f"{k}:off": sorted(set(range(n)) - set(on))}
    seen, keep = set(), {}
    for k, v in out.items():
        if v and tuple(v) not in seen:
            seen.add(tuple(v))
            keep[k] = v
    return keep


def score(run):
    run = Path(run)
    t = stages.telem(run / "telem")
    if t is None:
        raise FileNotFoundError(f"no telemetry in {run / 'telem'} yet")
    T, n = t["level"].shape
    row0 = int(t["row"][0])
    G = stages._geometry(t, stages.SM64)
    lv, pos, act, hp = t["level"], t["pos"], t["action"].astype(np.int64), t["health"].astype(int)
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    d = np.hypot(x - STAKE[0], z - STAKE[1])
    bob, known = G["bob"], G["known"]
    up = bob & (y > 650)
    zone = up & (d < 900)
    m = {"known": known, "bob": bob, "out": known & ~bob, "far": bob & (x >= 2500), "zone": zone, "post": up & (d < 300), "top": bob & (d < 100) & (y > 940)}
    died = G["died"] & bob
    wet = win(G["wet"], -30, 0) > 0
    z0 = np.zeros((1, n), bool)
    cut = win(np.vstack([z0, lv[1:] != lv[:-1]]), -20, 20) > 0
    hit = bob & ~wet & ~cut & np.vstack([z0, (hp[1:] >> 8) < (hp[:-1] >> 8)]) & np.vstack([z0, lv[1:] == lv[:-1]])
    fence = bob & (np.linalg.norm(pos - FENCE, axis=-1) < 500)
    E = []
    add = lambda kind, b, k, v=1.0: E.append((kind, b, row0 + int(k), float(v)))
    for kind, mk in (("fence_tel", onset(fence) & (win(fence, -100, -1) == 0)), ("approach", onset(zone) & (win(zone, -100, -1) == 0)), ("death_t", died), ("hit_t", hit),
                     ("top_land", onset(bob & (act == GP_LAND) & (d < 100) & (y > 940))), ("stars", G["star"])):
        for k, b in zip(*np.nonzero(mk)):
            add(kind, b, k)
    for b in range(n):
        life = spans(bob[:, b])
        for j, (s, e) in enumerate(life):
            add("entries", b, s)
            f = np.flatnonzero(fence[s:e + 1, b])
            if len(f):
                f = s + f[0]
                add("first_fence", b, f)
                add("ff900", b, f, zone[f:f + 60 * HZ + 1, b].any())
            if e < T - 1 and known[e + 1, b] and j + 1 < len(life):
                add("reent_d" if died[s:e + 2, b].any() else "reent_x", b, e, (life[j + 1][0] - e) / HZ)
        for s, e in spans(zone[:, b], 3 * HZ):
            add("visits", b, s)
            add("v300_s", b, s, m["post"][s:e + 1, b].sum() / HZ)
            add("low_exit", b, s, (bob[e + 1:e + 1 + 10 * HZ, b] & (y[e + 1:e + 1 + 10 * HZ, b] < 300)).any())
    return t, m, E, n, row0, {"died": died, "hit": hit, "wet": wet, "gp": onset(bob & (act == GP) & (d < 150) & (y > 900))}


def own(run, row0, T, n, bob, wet, E):
    run, inc = Path(run), lambda k, b: 0 <= k - row0 < T and 0 <= b < n and bool(bob[k - row0, b])
    fire = {}
    for r in jl(run / "chain.jsonl"):
        if r.get("kind") == "advance":
            E.append((f"adv:{r.get('wp')}", int(r["env"]), int(r["tick"]), 1.0))
            if r.get("wp") == "fence_at_ramp":
                E.append(("fence_own", int(r["env"]), int(r["tick"]), 1.0))
        elif r.get("kind") in ("lost", "found"):
            E.append((r["kind"], int(r["env"]), int(r["tick"]), 1.0))
    ev = jl(run / "events.jsonl")
    for r in ev:
        k, b, kind = int(r.get("tick", -1)), int(r.get("env", -1)), r.get("kind")
        if kind in ("restart", "retry", "restart_failed", "holdoff", "exit", "entry"):
            E.append(({"restart_failed": "rfail"}.get(kind, kind), b, k, 1.0))
        elif kind in ("hit", "death") and inc(k, b) and not (kind == "hit" and wet[k - row0, b]):
            E.append((kind + "_s", b, k, 1.0))
    xp = jl(run / "experiments.jsonl")
    for r in xp:
        if r.get("kind") == "delay" and r.get("what") == "gap":
            g = int(r.get("delay", r.get("d", -1)))
            name = next((nm for nm, lo, hi in BINS if lo <= g <= hi), "gap?")
            fire.setdefault(int(r["env"]), []).append((int(r["tick"]), name))
            E.append((f"fire:{name}", int(r["env"]), int(r["tick"]), 1.0))
    return ev, xp, fire


def pounds(gp, fire, row0, E):
    for k, b in zip(*np.nonzero(gp)):
        k = row0 + int(k)
        last = [nm for tk, nm in fire.get(int(b), []) if k - 15 * HZ <= tk <= k]
        E.append((f"gp:{last[-1] if last else 'none'}", int(b), k, 1.0))


def table(m, E, bodies, row0, w):
    T = m["known"].shape[0]
    nb = (row0 + T - 1) // w + 1
    bs = set(bodies)
    tick = {k: sum(np.bincount((row0 + np.flatnonzero(m[k][:, b])) // w, minlength=nb) for b in bodies) for k in m}
    cnt, val = {}, {}
    for kind, b, k, v in E:
        if b in bs and 0 <= k // w < nb:
            cnt.setdefault(kind, np.zeros(nb))[k // w] += 1 if kind not in ("ff900", "low_exit") else v
            val.setdefault(kind, [[] for _ in range(nb)])[k // w].append(v)
    rows = []
    for j in list(range(nb)) + [None]:
        sl = slice(None) if j is None else slice(j, j + 1)
        t = {k: float(np.sum(v[sl])) for k, v in tick.items()}
        c = {k: float(np.sum(v[sl])) for k, v in cnt.items()}
        med = lambda k: float(np.median(sum(val[k][sl], []))) if k in val and sum(val[k][sl], []) else None
        bh, ch = t["known"] / HOUR, t["bob"] / HOUR
        r = {"window": "total" if j is None else j, "body_h": bh, "course_h": ch, "course": t["bob"] / max(t["known"], 1), "castle": t["out"] / max(t["known"], 1),
             "far_east": t["far"] / max(t["bob"], 1), "zone_s": t["zone"] / HZ, "post_s": t["post"] / HZ, "top_s": t["top"] / HZ, "reent_x": med("reent_x"), "reent_d": med("reent_d"),
             "v300_s": med("v300_s"), "n_reent_x": c.get("reent_x", 0), "n_reent_d": c.get("reent_d", 0)}
        r |= {k: v for k, v in c.items() if k not in ("reent_x", "reent_d", "v300_s")}
        r |= {"entries_bh": c.get("entries", 0) / max(bh, 1e-9), "approach_bh": c.get("approach", 0) / max(bh, 1e-9), "ff900_share": c.get("ff900", 0) / max(c.get("first_fence", 0), 1),
              "rfail_share": c.get("rfail", 0) / max(c.get("restart", 0), 1)}
        r |= {f"{k}_ch": c.get(k, 0) / ch if ch > 0 else None for k in ("hit_t", "death_t", "hit_s", "death_s", "fence_own", "fence_tel", "approach")}
        r |= {f"gp/fire:{nm}": c.get(f"gp:{nm}", 0) / c[f"fire:{nm}"] if c.get(f"fire:{nm}") else None for nm, _, _ in BINS}
        rows.append(r)
    return rows


def sensed(E, t0, died, hit, wet, row0):
    T = died.shape[0]
    tel = {k: [(b, k_) for kind, b, k_, _ in E if kind == k and k_ >= t0] for k in ("death_t", "hit_t", "death_s", "hit_s")}
    near = lambda arr, b, lo, hi: bool(arr[max(lo - row0, 0):max(min(hi - row0 + 1, T), 0), b].any())
    s_d = [near(died, b, k - 150, k) for b, k in tel["death_s"]]
    r_d = [any(b2 == b and k <= k2 <= k + 150 for b2, k2 in tel["death_s"]) for b, k in tel["death_t"]]
    s_h = [near(hit, b, k - 10, k + 10) for b, k in tel["hit_s"]]
    r_h = [any(b2 == b and abs(k2 - k) <= 10 for b2, k2 in tel["hit_s"]) for b, k in tel["hit_t"]]
    f = lambda v: (float(np.mean(v)) if v else None, len(v))
    return {"death_precision": f(s_d), "death_recall": f(r_d), "hit_precision": f(s_h), "hit_recall": f(r_h)}


def process(run, trainers, E, now):
    run = Path(run)
    logs = jl(run / "log.jsonl")
    last = logs[-1] if logs else {}
    n = json.load(open(run / "store" / "meta.json"))["n"] if (run / "store" / "meta.json").exists() else 0
    size = lambda f: (run / "store" / f).stat().st_size if (run / "store" / f).exists() else None
    age = lambda p: now - p.stat().st_mtime if p.exists() else None
    p = {"tick": last.get("tick"), "start_tick": int(last.get("start_tick") or 0), "tps": last.get("tps"), "minutes": last.get("minutes"), "log_age_s": age(run / "log.jsonl"), "stop": (run / "STOP").exists(),
         "tok_rows": size("tok.bin") // (n * TOKB) if n and size("tok.bin") is not None else None, "ev_rows": size("ev.bin") // n if n and size("ev.bin") is not None else None,
         "tok_age_s": age(run / "store" / "tok.bin"), "ev_age_s": age(run / "store" / "ev.bin"), "disk_free_gb": shutil.disk_usage(run).free / 2 ** 30,
         "lost": last.get("chain_lost"), "found": last.get("chain_found"), "advances": {}}
    for kind, b, k, v in E:
        if kind.startswith("adv:"):
            p["advances"][kind[4:]] = p["advances"].get(kind[4:], 0) + 1
    p["grounder"] = {}
    for f in RAW:
        if (run / f).exists():
            rows = jl(run / f)
            p["grounder"][f] = {"calls": len(rows), "errors": sum(str(r.get("status", "")).startswith("error") for r in rows), "age_s": age(run / f)}
    xp = jl(run / "experiments.jsonl")
    rel = [r for r in xp if r.get("kind") == "reload"]
    price = [r for r in xp if "price" in r or "prices" in r or r.get("kind") == "price"]
    p["scorer"] = {"reloads": len(rel), "last_reload_tick": rel[-1].get("tick") if rel else None, "last_price": price[-1] if price else None}
    p["trainers"] = {}
    for f in sorted(set(g for pat in trainers for g in glob.glob(pat))):
        rows = jl(f)
        st = [r for r in rows if r.get("event") == "step"]
        sv = [r for r in rows if r.get("event") == "save"]
        t0 = next((r["time"] for r in rows if "time" in r), now)
        p["trainers"][f] = {"step": st[-1]["step"] if st else None, "sps": st[-1].get("sps") if st else None, "saves": len(sv), "save_age_s": now - (sv[-1]["time"] if sv else t0),
                            "ended": any(r.get("event") == "end" for r in rows)}
    p["alive"] = p["log_age_s"] is not None and p["log_age_s"] < 180 and not p["stop"]
    return p


def alerts(res, p, state, now, min_tps=300):
    out, alive = [], p["alive"]
    if alive and p["tps"] is not None and p["tps"] < min_tps:
        out.append((f"tps < {min_tps}", p["tps"]))
    for c in ("tok", "ev"):
        if alive and p[f"{c}_age_s"] is not None and p[f"{c}_age_s"] > 300:
            out.append((f"{c} rows idle 5 min", round(p[f"{c}_age_s"])))
    if p["ev_rows"] is not None and p["tok_rows"] is not None and abs(p["ev_rows"] - p["tok_rows"]) > 1:
        out.append(("ev rows != tok rows", f"{p['ev_rows']} vs {p['tok_rows']}"))
    for f, tr in p["trainers"].items():
        if not tr["ended"] and tr["save_age_s"] > 1800:
            out.append(("no trainer save 30 min", f"{Path(f).name} {tr['save_age_s']:.0f} s"))
    if alive and p["trainers"] and p["tick"] and (p["minutes"] or 0) > 30:
        lr = p["scorer"]["last_reload_tick"]
        secs = (p["tick"] - (lr if lr is not None else 0)) / max(p["tps"] or 1, 1)
        if secs > 1800:
            out.append(("no scorer reload 30 min", round(secs)))
    g = p["grounder"]
    if alive and g and min(v["age_s"] for v in g.values()) > 300:
        out.append(("no grounder verdict 5 min", round(min(v["age_s"] for v in g.values()))))
    err, prev = sum(v["errors"] for v in g.values()), state.get("grounder")
    if prev and now > prev[0]:
        rate = (err - prev[1]) / ((now - prev[0]) / 60)
        if rate > 1:
            out.append(("grounder exceptions > 1/min", round(rate, 2)))
    state["grounder"] = (now, err)
    dp = res["sensed"]["death_precision"]
    if dp[0] is not None and dp[1] >= 5 and dp[0] < 0.8:
        out.append(("sensed death precision < 0.8", f"{dp[0]:.2f} n={dp[1]}"))
    allw = res["arms"]["all"]["rows"]
    last = [r for r in allw if r["window"] != "total"][-1]
    if last["castle"] > 0.5:
        out.append(("castle share > 50%", round(last["castle"], 3)))
    re = res["recent"]
    if re["reentry_median"] is not None and re["reentry_median"] > 120:
        out.append(("re-entry median > 120 s", re["reentry_median"]))
    if re["restarts"] >= 5 and re["rfail"] / re["restarts"] > 0.2:
        out.append(("restart_failed > 20%", f"{re['rfail']}/{re['restarts']}"))
    if p["disk_free_gb"] < 300:
        out.append(("disk < 300 GB", round(p["disk_free_gb"])))
    for name, v in res["recent"]["course30"].items():
        if v == 0:
            out.append(("arm without course time 30 min", name))
    return out


class Frames:
    def __init__(self, run, b):
        self.files = []
        for f in sorted(glob.glob(f"{run}/episodes/e{b:02d}_*.npz")):
            z = np.load(f)
            self.files.append((f, z["tick"], z["film_tick"] if "film_tick" in z.files else np.zeros(0, np.int32)))

    def get(self, t0, t1, film):
        out = []
        for f, tk, ft in self.files:
            k = ft if film else tk
            if not len(k) or k[-1] < t0 or k[0] > t1:
                continue
            z = np.load(f)
            off, buf = (z["film_off"], z["film_jpg"]) if film else (z["off"], z["jpg"])
            out += [(int(k[j]), buf[off[j]:off[j + 1]].tobytes()) for j in np.flatnonzero((k >= t0) & (k <= t1))]
        return sorted(out)


def tile(fr, t, b, row0, size, cols, n):
    fr = fr[::max(1, -(-len(fr) // n))][:n]
    ims = []
    for k, jpg in fr:
        im = cv2.resize(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), size)
        r = k - row0
        if 0 <= r < len(t["level"]):
            p = t["pos"][r, b]
            dd = np.hypot(p[0] - STAKE[0], p[2] - STAKE[1])
            lab = f"{k / HZ:.1f}s L{t['level'][r, b]} y{p[1]:.0f} d{dd:.0f} {t['action'][r, b]:08x}" if size[0] >= 200 else f"{k / HZ:.0f}s y{p[1]:.0f} d{dd:.0f}"
            if "has" in t and t["has"][r, b]:
                g = t["goal"][r, b]
                cv2.circle(im, (int(g[0] * size[0] / 320), int(g[1] * size[1] / 240)), max(3, size[0] // 40), (0, 0, 255), 1)
        else:
            lab = f"{k / HZ:.1f}s"
        cv2.rectangle(im, (0, 0), (size[0], 11), (0, 0, 0), -1)
        cv2.putText(im, lab, (2, 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        ims.append(im)
    if not ims:
        return None
    while len(ims) % cols:
        ims.append(np.zeros_like(ims[0]))
    return np.vstack([np.hstack(ims[r:r + cols]) for r in range(0, len(ims), cols)])


def sheets(run, out, t, E, row0):
    made = {}
    for kind, lo, hi in (("first_fence", -5 * HZ, 60 * HZ), ("visits", -10 * HZ, 20 * HZ)):
        ev = [e for e in E if e[0] == kind]
        if not ev:
            continue
        _, b, k, _ = max(ev, key=lambda e: e[2])
        fr = Frames(run, b)
        parts = [p for p in (tile(fr.get(k + lo, k + hi, False), t, b, row0, (120, 90), 12, 48), tile(fr.get(k - 14, k + 30, True), t, b, row0, (240, 180), 6, 30)) if p is not None]
        if parts:
            path = Path(out) / "sheets" / f"{'fence' if kind == 'first_fence' else 'post'}_b{b:02d}_t{k:08d}.jpg"
            path.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(path), np.vstack([np.pad(q, ((0, 0), (0, max(x.shape[1] for x in parts) - q.shape[1]), (0, 0))) for q in parts]), [cv2.IMWRITE_JPEG_QUALITY, 80])
            made[kind] = str(path)
        else:
            made[kind] = f"no frames for body {b} at tick {k}"
    return made


ROWS = ("body_h", "course_h", "course", "castle", "entries", "entries_bh", "restart", "retry", "rfail", "rfail_share", "reent_x", "n_reent_x", "reent_d", "n_reent_d", "fence_own", "fence_own_ch",
        "fence_tel", "fence_tel_ch", "first_fence", "ff900", "ff900_share", "far_east", "approach", "approach_bh", "approach_ch", "zone_s", "post_s", "top_s", "visits", "v300_s", "low_exit",
        *[f"fire:{nm}" for nm, _, _ in BINS], *[f"gp:{nm}" for nm, _, _ in BINS], "gp:none", *[f"gp/fire:{nm}" for nm, _, _ in BINS], "top_land", "stars",
        "hit_t", "hit_t_ch", "death_t", "death_t_ch", "hit_s", "hit_s_ch", "death_s", "death_s_ch", "lost", "found")


def fmt(name, bodies, rows, last):
    rows = [r for r in rows if r["window"] != "total" and r["body_h"] > 0][-last:] + [rows[-1]]
    head = f"{'':>14}" + "".join(f"{('w' + str(r['window'])) if r['window'] != 'total' else 'total':>10}" for r in rows)
    out = [f"arm {name} (bodies {','.join(map(str, bodies))})", head]
    for k in ROWS:
        vals = [r.get(k, 0) for r in rows]
        if all(v in (0, None) for v in vals) and k not in ("body_h", "course", "entries", "death_t", "hit_t"):
            continue
        out.append(f"{k:>14}" + "".join(f"{'-':>10}" if v is None else f"{v:>10.3f}" if isinstance(v, float) and v != int(v) else f"{int(v):>10d}" for v in vals))
    return "\n".join(out)


def funnel(run, out=None, hours=1 / 3, draw=True, trainers=(), last=6, state=None, min_tps=300):
    run = Path(run)
    out = Path(out or run)
    out.mkdir(parents=True, exist_ok=True)
    now, w = time.time(), int(round(hours * HOUR))
    t, m, E, n, row0, tel = score(run)
    T = m["known"].shape[0]
    ev, xp, fire = own(run, row0, T, n, m["bob"], tel["wet"], E)
    pounds(tel["gp"], fire, row0, E)
    res = {"run": str(run), "bodies": n, "ticks": T, "row0": row0, "window_ticks": w, "definitions": DEFS, "arms": {}}
    groups = arms(run, n)
    for name, bodies in groups.items():
        res["arms"][name] = {"bodies": bodies, "rows": table(m, E, bodies, row0, w)}
    p = process(run, trainers, E, now)
    res["process"] = p
    t2 = max(row0 + T - 2 * HOUR, p["start_tick"])
    res["sensed"] = sensed(E, t2, tel["died"], tel["hit"], tel["wet"], row0)
    res["sensed_from"] = t2
    rec = [e for e in E if e[2] >= t2]
    re = [e[3] for e in rec if e[0] in ("reent_x", "reent_d")]
    res["recent"] = {"reentry_median": float(np.median(re)) if re else None, "restarts": sum(e[0] == "restart" for e in rec), "rfail": sum(e[0] == "rfail" for e in rec),
                     "course30": {nm: int(m["bob"][-HOUR // 2:, bs].sum()) for nm, bs in groups.items()} if T >= HOUR // 2 else {}}
    if draw:
        res["sheets"] = sheets(run, out, t, E, row0)
    state = {} if state is None else state
    res["alerts"] = alerts(res, p, state, now, min_tps)
    if res["alerts"]:
        with open(out / "ALERTS.txt", "a") as fh:
            for rule, v in res["alerts"]:
                fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{rule}\t{v}\n")
    else:
        (out / "ALERTS.txt").touch()
    text = [f"funnel {run}  ticks {row0}..{row0 + T - 1}  bodies {n}  window {w} ticks  written {time.strftime('%H:%M:%S')}", "definitions:"]
    text += [f"  {k}: {v}" for k, v in DEFS.items()]
    text += [fmt(nm, a["bodies"], a["rows"], last) for nm, a in res["arms"].items()]
    s = res["sensed"]
    text.append(f"sensed vs telemetry, last 2 h from tick {res['sensed_from']} (not before this launch's start_tick) (value, n): " + ", ".join(f"{k} {v[0] if v[0] is None else round(v[0], 3)} n={v[1]}" for k, v in s.items()))
    text.append(f"process: tick {p['tick']} tps {p['tps']} tok_rows {p['tok_rows']} ev_rows {p['ev_rows']} disk_free {p['disk_free_gb']:.0f} GB alive {p['alive']}")
    text.append(f"advances per waypoint: {p['advances']}; lost {p['lost']} found {p['found']}; grounder {p['grounder']}")
    text.append(f"scorer: {p['scorer']}; trainers: {p['trainers']}")
    if draw:
        text.append(f"sheets: {res['sheets']}")
    text.append(f"alerts: {res['alerts'] or 'none'}")
    json.dump(res, open(out / "funnel.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    (out / "funnel.txt").write_text("\n\n".join(text) + "\n")
    return res, "\n\n".join(text)


REG = ("chomp", "bridge", "ditch", "far_east", "start", "low", "upper")
REG_DEF = ("telemetry, first match wins: chomp < 900 units of the stake at y > 650; bridge x -850..750, z 5200..6100, y > 280; ditch x 900..2000, z 3500..5000, y < 300; "
           "far_east x >= 2500; start x < -850, z > 3000; low y < 300; upper the rest")


def region(pos, bob):
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    d = np.hypot(x - STAKE[0], z - STAKE[1])
    ms = ((d < 900) & (y > 650), (x > -850) & (x < 750) & (y > 280) & (z > 5200) & (z < 6100), (x > 900) & (x < 2000) & (z > 3500) & (z < 5000) & (y < 300), x >= 2500,
          (x < -850) & (z > 3000), y < 300, np.ones(x.shape, bool))
    r = np.full(x.shape, -1, np.int8)
    for i in reversed(range(len(ms))):
        r[ms[i]] = i
    r[~bob] = -1
    return r


def per_body(r, masks):
    out = np.zeros((len(masks), r.shape[1], len(REG)))
    for j, mk in enumerate(masks):
        k, b = np.nonzero(mk & (r >= 0))
        np.add.at(out[j], (b, r[k, b]), 1)
    return out


def store_rows(names):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from crl_gate import Run, held
    from couch.agent.crl import Source
    out = {}
    for nm in names:
        r, s = Run(nm), Source(Path(RUNS) / nm / "store")
        R = min(r.R, s.R)
        tr = np.broadcast_to(~held(np.arange(r.n)), (R, r.n))
        c = per_body(region(r.pos[:R], r.lv[:R] == 9), (tr, tr & (s.hit[:R] > 0), tr & (s.death[:R] > 0))).sum(1)
        out[nm] = {"rows": int(R * r.n), "aligned_rows": int((r.trow[:R] >= 0).sum() * r.n), "course_rows": int(c[0].sum()), "hit_labels": bool(s.sense)}
        out[nm] |= {g: {"rows": int(c[0, i]), "hit": int(c[1, i]), "death": int(c[2, i])} for i, g in enumerate(REG)}
    return out


def indexed(files):
    roots = {}
    for f in files:
        for r in jl(f):
            if r.get("event") == "start":
                roots |= {k: v.get("rows") for k, v in r.get("stores", {}).items()}
            elif r.get("event") == "reindex":
                roots |= {k: roots.get(k) for k in [*r.get("grown", {}), *r.get("cells", {})]}
    return roots


def rate(ev, tk, B, rng):
    i = rng.integers(0, len(ev), (B, len(ev)))
    with np.errstate(invalid="ignore", divide="ignore"):
        return ev[i].sum(1) / tk[i].sum(1) * HOUR


def ci(v):
    v = v[np.isfinite(v)]
    return [round(float(q), 3) for q in np.percentile(v, [5, 95])] if len(v) else None


def regions(runs, ref=None, B=2000, stores=(), trainers=(), out=None):
    rng, G = np.random.default_rng(0), {}
    for run in runs:
        t, m, E, n, row0, tel = score(run)
        tk, hit, died = per_body(region(t["pos"], m["bob"]), (m["bob"], tel["hit"], tel["died"]))
        for nm, bodies in arms(run, n).items():
            G[f"{Path(run).name}/{nm}" if len(runs) > 1 else nm] = (tk[bodies], hit[bodies] + died[bodies], hit[bodies], died[bodies])
    ref = ref if ref in G else next((k for k in G if k.endswith("crl:C")), next(iter(G)))
    rows = store_rows(stores)
    tr = np.array([sum(v[g]["rows"] for v in rows.values()) for g in REG]) if rows else None
    sparse = tr < np.median(tr) if rows else None
    res = {"runs": [str(x) for x in runs], "regions": REG, "definition": REG_DEF, "ref": ref, "boot": B, "train_rows": rows, "indexed_roots": indexed(trainers),
           "sparse": [REG[i] for i in np.flatnonzero(sparse)] if rows else None, "groups": {}}
    pool = lambda a, sel: a[:, sel].sum(1, keepdims=True)
    for nm, (tk, hd, hit, died) in G.items():
        bs = rate(np.c_[hd, hd.sum(1)], np.c_[tk, tk.sum(1)], B, rng)
        g = {"bodies": len(tk), "course_s": float(tk.sum() / HZ), "hits": int(hit.sum()), "deaths": int(died.sum()), "hd_ch": float(hd.sum() / max(tk.sum(), 1) * HOUR), "hd_ch_ci90": ci(bs[:, -1]), "cells": {}}
        for i, reg in enumerate(REG):
            c = tk[:, i].sum()
            g["cells"][reg] = {"course_s": float(c / HZ), "bodies_in": int((tk[:, i] > 0).sum()), "hits": int(hit[:, i].sum()), "deaths": int(died[:, i].sum()),
                               "hd_ch": float(hd[:, i].sum() / c * HOUR) if c else None, "hd_ch_ci90": ci(bs[:, i]) if c else None}
        g["boot"] = bs
        res["groups"][nm] = g
    for nm, (tk, hd, hit, died) in G.items():
        if nm == ref:
            continue
        g, r = res["groups"][nm], res["groups"][ref]
        with np.errstate(invalid="ignore", divide="ignore"):
            q = g["boot"] / r["boot"]
        g["vs_ref"] = {reg: {"ratio": g["cells"][reg]["hd_ch"] / r["cells"][reg]["hd_ch"] if g["cells"][reg]["hd_ch"] is not None and r["cells"][reg]["hd_ch"] else None, "ci90": ci(q[:, i])}
                       for i, reg in enumerate(REG)}
        g["vs_ref"]["total"] = {"ratio": g["hd_ch"] / r["hd_ch"] if r["hd_ch"] else None, "ci90": ci(q[:, -1])}
        if rows:
            Rt, Rh = G[ref][:2]
            for key, sel in (("sparse", sparse), ("dense", ~sparse)):
                a, b = rate(pool(hd, sel), pool(tk, sel), B, rng)[:, 0], rate(pool(Rh, sel), pool(Rt, sel), B, rng)[:, 0]
                pa, pb = hd[:, sel].sum() / max(tk[:, sel].sum(), 1), Rh[:, sel].sum() / max(Rt[:, sel].sum(), 1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    g[key] = {"regions": [REG[i] for i in np.flatnonzero(sel)], "course_s": float(tk[:, sel].sum() / HZ), "ref_course_s": float(Rt[:, sel].sum() / HZ),
                              "events": int(hd[:, sel].sum()), "ref_events": int(Rh[:, sel].sum()), "ratio": float(pa / pb) if pb else None, "ci90": ci(a / b)}
            s, d = g["sparse"], g["dense"]
            held_ = s["ci90"] is not None and s["ci90"][1] < 1
            g["statement"] = (f"{nm} vs {ref}, (hits+deaths)/course-h ratio: regions with few training rows ({','.join(s['regions'])}) {s['ratio'] and round(s['ratio'], 3)} CI90 {s['ci90']} "
                              f"[{s['events']} vs {s['ref_events']} events, {s['course_s']:.0f} vs {s['ref_course_s']:.0f} course-s]; dense ({','.join(d['regions'])}) {d['ratio'] and round(d['ratio'], 3)} CI90 {d['ci90']} "
                              f"[{d['events']} vs {d['ref_events']} events]: " + ("the reduction holds where training rows are few" if held_ else "no reduction shown where training rows are few"))
    for g in res["groups"].values():
        del g["boot"]
    L = [f"regions {' '.join(map(str, runs))}  ref {ref}  body bootstrap {B}, CI90", f"  {REG_DEF}",
         "  s = course-seconds in the region, n = bodies with time there, hd_ch = (telemetry hits + deaths) per course-hour there, /ref = ratio to the ref group"]
    if rows:
        L.append(f"{'train-body rows':>16}" + "".join(f"{g:>24}" for g in REG))
        L += [f"{nm:>16}" + "".join(f"{v[g]['rows']:>11d} hit{v[g]['hit']:>4d} d{v[g]['death']:>3d}" for g in REG) + f"   (of {v['course_rows']} course rows, {v['rows']} rows, hit labels {v['hit_labels']})" for nm, v in rows.items()]
        L.append(f"  sparse = training rows below the median region: {res['sparse']}")
    if trainers:
        known = [v for v in res["indexed_roots"].values() if v]
        L.append(f"  trainer-indexed stores: {len(res['indexed_roots'])} roots, {sum(known)} store ticks at trainer start in {len(known)} of them")
    for nm, g in res["groups"].items():
        v = g.get("vs_ref", {}).get("total")
        L.append(f"{nm}: {g['bodies']} bodies, {g['course_s']:.0f} course-s, hits {g['hits']} deaths {g['deaths']}, hd_ch {g['hd_ch']:.2f} {g['hd_ch_ci90']}" + ("" if v is None else f"  /ref {v['ratio'] and round(v['ratio'], 3)} {v['ci90']}"))
        for reg in REG:
            c, v = g["cells"][reg], g.get("vs_ref", {}).get(reg)
            L.append(f"  {reg:>9} s {c['course_s']:8.0f} n {c['bodies_in']:2d} hits {c['hits']:4d} deaths {c['deaths']:3d} hd_ch " + ("     -" if c["hd_ch"] is None else f"{c['hd_ch']:6.2f} {c['hd_ch_ci90']}")
                     + ("" if v is None else f"  /ref {'-' if v['ratio'] is None else round(v['ratio'], 3)} {v['ci90']}"))
        if "statement" in g:
            L.append("  " + g["statement"])
    text = "\n".join(L)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        Path(out).with_suffix(".txt").write_text(text + "\n")
    return res, text


PRIMARY = ("approach_ch", "hd_app", "dealt_ch")
SPOT = ("approach_ch", "zone_ch", "spot_ch", "hd_app", "hd_ch", "hit_ch", "death_ch", "dealt_ch", "ms_ch", "stars_ch", "fire_ch", "gp_app", "xpv_bit", "xpc_bit")
SPOT_DEF = {
    "approach_ch": ("approach", "course", 1, "telemetry approaches (onset < 900 units of the stake at y > 650 after >= 10 s outside) per course-hour"),
    "zone_ch": ("zone", "course", 1, "s in the zone (< 900 units of the stake, y > 650) per course-hour"),
    "spot_ch": ("spot_own", "course", 1, "own: chain.jsonl arrived at the program waypoint (--spot) per course-hour"),
    "hd_app": ("hd_visit", "approach", -1, "telemetry hits + deaths from a zone visit's start to 10 s after its end, per approach"),
    "hd_ch": ("hd", "course", -1, "telemetry in-course hits + deaths per course-hour (a lethal hit counts once as a hit and once as a death)"),
    "hit_ch": ("hit", "course", -1, "telemetry in-course hits per course-hour"),
    "death_ch": ("death", "course", -1, "telemetry in-course deaths per course-hour"),
    "dealt_ch": ("dealt_s", "course", 1, "own: sensed DEALT (events.jsonl kind dealt) at in-course ticks per course-hour"),
    "ms_ch": ("ms_s", "course", 1, "own: MILESTONE (events.jsonl kind milestone, Luna-verified) per course-hour"),
    "stars_ch": ("stars", "course", 1, "telemetry star increments per course-hour (scoring only)"),
    "fire_ch": ("fire", "course", 0, "program firings logged in experiments.jsonl (kinds delay, firing, experiment) per course-hour; programs are bootstraps, not learned skills"),
    "gp_app": ("gp", "approach", 1, "telemetry ground-pound onsets < 150 units of the stake at y > 900 per approach"),
    "xpv_bit": ("xpv_bit", "xpv", 0, "thinker experiments (experiments.jsonl kind experiment): variant firings with any sensed bit within 50 ticks, per variant firing"),
    "xpc_bit": ("xpc_bit", "xpc", 0, "the same for the experiment's control firings"),
}


def bits(r):
    v = r.get("bits")
    return any(bool(x) for x in v.values()) if isinstance(v, dict) else any(bool(x) for x in v) if isinstance(v, list) else bool(v)


def spot_events(run, row0, T, n, m, tel, spot):
    run, E = Path(run), []
    inb = lambda k, b: 0 <= k - row0 < T and 0 <= b < n
    add = lambda kind, b, k, v=1.0: E.append((kind, int(b), int(k), float(v)))
    hd = tel["hit"].astype(np.int64) + tel["died"].astype(np.int64)
    for b in range(n):
        for s, e in spans(m["zone"][:, b], 3 * HZ):
            add("hd_visit", b, row0 + s, hd[s:e + 1 + 10 * HZ, b].sum())
    for kind, mk in (("hd", tel["hit"]), ("hd", tel["died"]), ("hit", tel["hit"]), ("death", tel["died"]), ("gp", tel["gp"])):
        for k, b in zip(*np.nonzero(mk)):
            add(kind, b, row0 + k)
    for r in jl(run / "events.jsonl"):
        k, b, kind = int(r.get("row_tick", r.get("tick", -1))), int(r.get("env", -1)), r.get("kind")
        if kind == "dealt" and inb(k, b) and m["bob"][k - row0, b]:
            add("dealt_s", b, k)
        elif kind == "milestone" and inb(k, b):
            add("ms_s", b, k)
    for r in jl(run / "chain.jsonl"):
        if r.get("kind") == "arrived" and r.get("wp") == spot and inb(int(r["tick"]), int(r["env"])):
            add("spot_own", r["env"], r["tick"])
    for r in jl(run / "experiments.jsonl"):
        kind, k, b = r.get("kind"), int(r.get("tick", -1)), int(r.get("env", -1))
        if kind in ("delay", "firing", "experiment") and inb(k, b):
            add("fire", b, k)
        if kind == "experiment" and inb(k, b):
            c = "xpc" if r.get("control") else "xpv"
            add(c, b, k)
            add(c + "_bit", b, k, bits(r))
    return E


def grid(E, m, row0, T, n, w):
    H = (row0 + T - 1) // w + 1
    g = {}
    for kind, b, k, v in E:
        if 0 <= k // w < H and 0 <= b < n:
            g.setdefault(kind, np.zeros((H, n)))[k // w, b] += v
    for key, mk, unit in (("course", m["bob"], HOUR), ("zone", m["zone"], HZ), ("known", m["known"], 1)):
        k, b = np.nonzero(mk)
        a = np.zeros((H, n))
        np.add.at(a, ((row0 + k) // w, b), 1)
        g[key] = a / unit
    return g, H


def slope(y, x=None):
    x = np.arange(y.shape[-1], dtype=float) if x is None else np.asarray(x, float)
    ok = np.isfinite(y)
    c = ok.sum(-1)
    xm = np.where(ok, x, 0).sum(-1) / np.maximum(c, 1)
    ym = np.where(ok, y, 0).sum(-1) / np.maximum(c, 1)
    dx = np.where(ok, x - xm[..., None], 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (dx * np.where(ok, y - ym[..., None], 0)).sum(-1) / (dx ** 2).sum(-1)
    return np.where(c >= 2, s, np.nan)


def ratio(N, D):
    with np.errstate(invalid="ignore", divide="ignore"):
        r = N / D
    return np.where(np.isfinite(r), r, np.nan)


def curve(runs, pair=None, hours=1.0, B=2000, spot=None, out=None, seed=0):
    rng, w = np.random.default_rng(seed), int(round(hours * HOUR))
    spot = spot or next((x["id"] for x in json.load(open(CHAIN))["waypoints"] if x.get("program")), None)
    res = {"runs": [str(r) for r in runs], "window_ticks": w, "boot": B, "spot": spot, "definitions": {k: v[3] for k, v in SPOT_DEF.items()}, "runs_out": {}}
    L = []
    for run in runs:
        t, m, E, n, row0, tel = score(run)
        T = m["known"].shape[0]
        E += spot_events(run, row0, T, n, m, tel, spot)
        g, H = grid(E, m, row0, T, n, w)
        groups = arms(run, n) | {"parity:even": list(range(0, n, 2)), "parity:odd": list(range(1, n, 2))}
        a, b = tuple(pair) if pair and pair[0] in groups and pair[1] in groups else ("crl:V", "crl:W") if "crl:V" in groups and "crl:W" in groups else ("parity:even", "parity:odd")
        z = lambda k: g.get(k, np.zeros((H, n)))
        boot = {nm: rng.integers(0, len(groups[nm]), (B, len(groups[nm]))) for nm in (a, b)}
        kh = z("known").sum(1)
        full = kh >= 0.5 * kh.max()
        perm = np.argsort(rng.random((B, len(groups[a]) + len(groups[b]))), 1)
        R = {"pair": [a, b], "bodies": {a: groups[a], b: groups[b]}, "windows": H, "course_h": {nm: z("course")[:, groups[nm]].sum(1).round(3).tolist() for nm in (a, b)},
             "body_h": {nm: (z("known")[:, groups[nm]].sum(1) / HOUR).round(3).tolist() for nm in (a, b)}, "partial": np.flatnonzero(~full).tolist(), "metrics": {}}
        L += [f"curve {run}  pair {a} (n={len(groups[a])}) vs {b} (n={len(groups[b])})  windows of {w} ticks  spot {spot}  body bootstrap {B}, CI90",
              f"  course-h {a}: {R['course_h'][a]}", f"  course-h {b}: {R['course_h'][b]}", f"  partial windows (< half the fullest window's body-hours, left out of slopes): {R['partial']}"]
        for key in SPOT:
            num, den, sign, txt = SPOT_DEF[key]
            if num not in g and num not in ("approach", "zone", "hd", "hit", "death"):
                continue
            M, bs = {}, groups[a] + groups[b]
            for nm in (a, b):
                N, D = z(num)[:, groups[nm]], z(den)[:, groups[nm]]
                M[nm] = {"est": ratio(N.sum(1), D.sum(1)), "rep": ratio(N.T[boot[nm]].sum(1), D.T[boot[nm]].sum(1)), "n": N.sum(1), "d": D.sum(1),
                         "all": ratio(N.sum(), D.sum()), "all_rep": ratio(N.T[boot[nm]].sum((1, 2)), D.T[boot[nm]].sum((1, 2)))}
            Nq, Dq, na = z(num)[:, bs][:, perm], z(den)[:, bs][:, perm], len(groups[a])
            qa, qb = ratio(Nq[..., :na].sum(-1), Dq[..., :na].sum(-1)).T, ratio(Nq[..., na:].sum(-1), Dq[..., na:].sum(-1)).T
            null_s, null_t = slope(np.where(full, qa, np.nan)) - slope(np.where(full, qb, np.nan)), ratio(Nq[..., :na].sum((0, 2)), Dq[..., :na].sum((0, 2))) - ratio(Nq[..., na:].sum((0, 2)), Dq[..., na:].sum((0, 2)))
            obs_s, obs_t = slope(np.where(full, M[a]["est"], np.nan)[None])[0] - slope(np.where(full, M[b]["est"], np.nan)[None])[0], M[a]["all"] - M[b]["all"]
            pv = lambda null, obs: None if not np.isfinite(obs) or not np.isfinite(null).any() else round(float(np.mean(np.abs(null[np.isfinite(null)]) >= abs(obs) - 1e-12)), 4)
            cut = lambda v: np.where(full, v, np.nan)
            sa, sb = slope(cut(M[a]["rep"])), slope(cut(M[b]["rep"]))
            f = lambda v: None if not np.isfinite(v) else round(float(v), 4)
            nev = float(z(num)[:, bs].sum())
            row = {"sign": sign, "events": nev, "per_window": [], "slope": {a: [f(slope(cut(M[a]["est"])[None])[0]), ci(sa)], b: [f(slope(cut(M[b]["est"])[None])[0]), ci(sb)], "diff": ci(sa - sb), "perm_p": pv(null_s, obs_s)},
                   "total": {a: [f(M[a]["all"]), ci(M[a]["all_rep"])], b: [f(M[b]["all"]), ci(M[b]["all_rep"])], "diff": ci(M[a]["all_rep"] - M[b]["all_rep"]), "perm_p": pv(null_t, obs_t)}}
            for j in range(H):
                row["per_window"].append({"w": j, "diff": ci(M[a]["rep"][:, j] - M[b]["rep"][:, j])} | {nm: [f(M[nm]["est"][j]), ci(M[nm]["rep"][:, j]), round(float(M[nm]["n"][j]), 3), round(float(M[nm]["d"][j]), 3)] for nm in (a, b)})
            sd, sp = row["slope"]["diff"], row["slope"]["perm_p"]
            up = lambda q: q is not None and (q[0] > 0 if sign > 0 else q[1] < 0)
            down = lambda q: q is not None and (q[1] < 0 if sign > 0 else q[0] > 0)
            al = 0.05 / len(PRIMARY)
            row["primary"], row["alpha"] = key in PRIMARY, al if key in PRIMARY else None
            row["verdict"] = ("no direction" if not sign else "secondary, no claim" if key not in PRIMARY else f"too few events ({nev:g}, need {MIN_EV}) or windows" if sd is None or sp is None or nev < MIN_EV
                              else f"{a} improves faster than {b}" if up(sd) and sp < al else f"{b} improves faster than {a}" if down(sd) and sp < al else f"slopes not separated (perm p {sp}, alpha {al:.4f})")
            R["metrics"][key] = row
            L.append(f"{key}: {txt}  ({'higher' if sign > 0 else 'lower' if sign < 0 else 'no direction'} is better)")
            L.append(f"  {'w':>3} {a:>34} {b:>34} {'diff CI90':>22}")
            c = lambda v: "-" if v[0] is None else f"{v[0]:.3f} {v[1]} n{v[2]:g}"
            L += [f"  {r['w']:>3} {c(r[a]):>34} {c(r[b]):>34} {str(r['diff']):>22}" for r in row["per_window"]]
            tt = row["total"]
            L.append(f"  all windows: {a} {tt[a]}  {b} {tt[b]}  diff CI90 {tt['diff']} perm p {tt['perm_p']}")
            L.append(f"  slope per window: {a} {row['slope'][a]}  {b} {row['slope'][b]}  diff CI90 {sd} perm p {sp}: {row['verdict']}")
        res["runs_out"][str(run)] = R
    text = "\n".join(L)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        Path(out).with_suffix(".txt").write_text(text + "\n")
    return res, text


def frozen(specs, twin=None, B=2000, spot=None, out=None, seed=0):
    rng = np.random.default_rng(seed)
    spot = spot or next((x["id"] for x in json.load(open(CHAIN))["waypoints"] if x.get("program")), None)
    G = {}
    for lab, run, h in list(specs) + ([twin] if twin else []):
        t, m, E, n, row0, tel = score(run)
        T = m["known"].shape[0]
        E += spot_events(run, row0, T, n, m, tel, spot)
        g, _ = grid(E, m, row0, T, n, row0 + T)
        G[lab] = (g, n, h, str(run))
    labs, x = [s[0] for s in specs], np.log1p([float(s[2]) for s in specs])
    res = {"specs": [[s[0], str(s[1]), s[2]] for s in specs], "twin": None if twin is None else [twin[0], str(twin[1]), twin[2]], "x": "log(1+hours)", "boot": B, "spot": spot,
           "definitions": {k: v[3] for k, v in SPOT_DEF.items()}, "course_h": {k: round(float(v[0]["course"].sum()), 3) for k, v in G.items()}, "metrics": {}}
    f = lambda v: None if not np.isfinite(v) else round(float(v), 4)
    L = [f"frozen checkpoints {', '.join(f'{k}@{v[2]}h ({v[1]} bodies, {res['course_h'][k]} course-h)' for k, v in G.items())}  spot {spot}  body bootstrap {B}, CI90, x = log(1+h)"]
    for key in SPOT:
        num, den, sign, txt = SPOT_DEF[key]
        if not any(num in v[0] for v in G.values()) and num not in ("approach", "zone", "hd", "hit", "death"):
            continue
        z = lambda g, k: g[k][0] if k in g else np.zeros(g["course"].shape[1])
        row, rep = {"sign": sign, "primary": key in PRIMARY, "points": {}}, {}
        for lab, (g, n, h, run) in G.items():
            N, D = z(g, num), z(g, den)
            i = rng.integers(0, n, (B, n))
            rep[lab] = ratio(N[i].sum(1), D[i].sum(1))
            row["points"][lab] = [f(ratio(N.sum(), D.sum())), ci(rep[lab]), round(float(N.sum()), 3), round(float(D.sum()), 3)]
        est = np.array([row["points"][k][0] if row["points"][k][0] is not None else np.nan for k in labs])
        row["slope"] = [f(slope(est[None], x)[0]), ci(slope(np.stack([rep[k] for k in labs], 1), x))] if len(labs) > 1 else None
        if twin is not None:
            a, b = labs[-1], twin[0]
            Na, Da, Nb, Db = z(G[a][0], num), z(G[a][0], den), z(G[b][0], num), z(G[b][0], den)
            Np, Dp, na = np.r_[Na, Nb], np.r_[Da, Db], len(Na)
            perm = np.argsort(rng.random((B, len(Np))), 1)
            null = ratio(Np[perm[:, :na]].sum(1), Dp[perm[:, :na]].sum(1)) - ratio(Np[perm[:, na:]].sum(1), Dp[perm[:, na:]].sum(1))
            obs = ratio(Na.sum(), Da.sum()) - ratio(Nb.sum(), Db.sum())
            p = None if not np.isfinite(obs) or not np.isfinite(null).any() else round(float(np.mean(np.abs(null[np.isfinite(null)]) >= abs(obs) - 1e-12)), 4)
            row["vs_twin"] = {"pair": [a, b], "diff": f(obs), "ci90": ci(rep[a] - rep[b]), "perm_p": p}
        al, sl, vt = 0.05 / len(PRIMARY), row["slope"], row.get("vs_twin")
        good = lambda q: q is not None and (q[0] > 0 if sign > 0 else q[1] < 0)
        nev = sum(row["points"][k][2] for k in row["points"])
        row["verdict"] = ("no direction" if not sign else "secondary, no claim" if key not in PRIMARY else f"too few events ({nev:g}, need {MIN_EV})" if nev < MIN_EV
                          else "learning shown: the frozen lineage improves with training hours and its end beats the twin" if sl and good(sl[1]) and vt and vt["perm_p"] is not None and vt["perm_p"] < al and good(vt["ci90"])
                          else f"not shown (slope CI90 {sl and sl[1]}, end vs twin perm p {vt and vt['perm_p']}, alpha {al:.4f})")
        res["metrics"][key] = row
        L.append(f"{key}: {txt}  ({'higher' if sign > 0 else 'lower' if sign < 0 else 'no direction'} is better)")
        L += [f"  {lab:>12} {'-' if v[0] is None else f'{v[0]:.3f}':>8} {str(v[1]):>22} n{v[2]:g} d{v[3]:g}" for lab, v in row["points"].items()]
        L.append(f"  slope over log(1+h): {sl}" + ("" if vt is None else f"  {vt['pair'][0]} - {vt['pair'][1]} {vt['diff']} CI90 {vt['ci90']} perm p {vt['perm_p']}") + f": {row['verdict']}")
    text = "\n".join(L)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        Path(out).with_suffix(".txt").write_text(text + "\n")
    return res, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="*")
    ap.add_argument("--out", default="")
    ap.add_argument("--regions", type=int, default=0, help="1: hits+deaths per course-hour by course region, per arm (prefixed by run when several), written to --out (.json, default <first run>/regions.json)")
    ap.add_argument("--ref", default=None, help="--regions: reference group (default crl:C, else the first)")
    ap.add_argument("--stores", default="", help="--regions: comma-separated store runs under runs/ for training rows per region, e.g. s4/n1,s3/x1K")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--hours", type=float, default=1 / 3)
    ap.add_argument("--watch", type=float, default=0, help="minutes between scoreboards; 0 = once")
    ap.add_argument("--times", type=int, default=0, help="with --watch: stop after this many scoreboards (0 = until the run has stopped)")
    ap.add_argument("--trainers", default="", help="comma-separated globs of crl_*_train.jsonl")
    ap.add_argument("--last", type=int, default=6)
    ap.add_argument("--draw", type=int, default=1)
    ap.add_argument("--min-tps", type=float, default=300, help="alert below this fleet tps (sum over bodies)")
    ap.add_argument("--curve", type=float, default=0, help="hours per window of the hard-spot learning curve per arm pair (curve.json/.txt; with --watch also every scoreboard); 0 = off")
    ap.add_argument("--pair", default="", help="--curve: the two groups compared, e.g. crl:V,crl:W (default crl:V,crl:W when present, else parity:even,parity:odd as an A/A control)")
    ap.add_argument("--spot", default="", help="--curve: the program waypoint id for own arrivals (default the first waypoint with a program in runs/s4/chain.json)")
    ap.add_argument("--frozen", default="", help="label=run@hours,...: frozen checkpoints of one lineage in training-hour order; hard-spot metrics per run (one window) with body CI90 and the slope over log(1+h) (frozen.json)")
    ap.add_argument("--twin", default="", help="--frozen: label=run@hours of the control twin, compared with the last --frozen run (body-label permutation p)")
    a = ap.parse_args()
    tr, state, k = [g for g in a.trainers.split(",") if g], {}, 0
    if a.regions:
        print(regions(a.run, a.ref, a.boot, [x for x in a.stores.split(",") if x], sorted(set(g for p in tr for g in glob.glob(p))), a.out or str(Path(a.run[0]) / "regions.json"))[1], flush=True)
        return
    if a.frozen:
        spec = lambda x: (x.split("=", 1)[0], x.split("=", 1)[1].rsplit("@", 1)[0], float(x.rsplit("@", 1)[1]))
        print(frozen([spec(x) for x in a.frozen.split(",") if x], spec(a.twin) if a.twin else None, a.boot, a.spot or None, a.out or "frozen.json")[1], flush=True)
        return
    if not a.run:
        ap.error("a run directory is required without --frozen")
    pair = tuple(a.pair.split(",")) if a.pair else None
    cpath = lambda: str(Path(a.out) if a.out.endswith(".json") else Path(a.out or a.run[0]) / "curve.json")
    if a.curve and not a.watch:
        print(curve(a.run, pair, a.curve, a.boot, a.spot or None, cpath())[1], flush=True)
        return
    a.run = a.run[0]
    while True:
        try:
            res, text = funnel(a.run, a.out or None, a.hours, bool(a.draw), tr, a.last, state, a.min_tps)
            print(text, flush=True)
            if a.curve:
                curve([a.run], pair, a.curve, a.boot, a.spot or None, str(Path(a.out or a.run) / "curve.json"))
        except Exception as e:
            res = None
            print(f"{time.strftime('%H:%M:%S')} funnel failed: {type(e).__name__} {e}", flush=True)
            with open(Path(a.out or a.run) / "ALERTS.txt", "a") as fh:
                fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\twatcher exception\t{type(e).__name__} {str(e)[:200]}\n")
        k += 1
        done = res is not None and not res["process"]["alive"] and ((Path(a.run) / "STOP").exists() or (res["process"]["log_age_s"] or 0) > max(1800, 2 * a.watch * 60))
        if not a.watch or (a.times and k >= a.times) or done:
            break
        time.sleep(a.watch * 60)


if __name__ == "__main__":
    main()
