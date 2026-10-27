import argparse
import collections
import glob
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ladder import stage
from landings import telemetry

DARK, WIN, PRE, LOOK, RUN, SETTLE, SPAN, STABLE = 3, 60, 10, 600, 3, 5, 25, 5
HUBS, EXIT, MATCH, DEATH_LAG = (6, 16, 26), 600, 30, 150
LUMINANCE, LEFT, FLOOR = True, True, 0


def store(S):
    S = Path(S)
    n = json.load(open(S / "meta.json"))["n"]
    raw, tk = np.fromfile(S / "count.bin", np.int16), np.fromfile(S / "tick.bin", np.int64)
    R = min(len(raw) // (n * 4), len(tk) // n, (S / "tok.bin").stat().st_size // (n * 19200), (S / "flag.bin").stat().st_size // n)
    flag = np.fromfile(S / "flag.bin", np.uint8)[:R * n].reshape(R, n)
    tok = np.memmap(S / "tok.bin", np.int8, "r", shape=(R, n, 15, 20, 64))
    count = raw[:R * n * 4].reshape(R, n, 4)
    lum = np.fromfile(S / "meter.bin", np.uint8)[:R * n].reshape(R, n) == 255 if (S / "hud.bin").exists() else None
    dark = lum if LUMINANCE and lum is not None and not lum.all() else (count == -1).all(-1)
    return n, count, tk[:R * n].reshape(R, n), flag, tok, dark


def fades(dark):
    d = np.r_[False, dark, False]
    a, b = np.flatnonzero(~d[:-1] & d[1:]), np.flatnonzero(d[:-1] & ~d[1:])
    return [(int(x), int(y)) for x, y in zip(a, b) if y - x >= DARK]


def reference(lives, a):
    before = lives[max(0, a - LOOK):a]
    before = before[before >= 0][-PRE:]
    return int(np.bincount(before).argmax()) if len(before) else None


def kind(lives, a, b, nxt=None):
    ref, after = reference(lives, a), lives[b:min(b + WIN, len(lives) if nxt is None else nxt)]
    after = after[after >= 0]
    if ref == FLOOR and not (after <= FLOOR).any():
        return "death"
    if ref is None or len(after) < RUN:
        return "unread"
    low = np.r_[False, after < ref, False]
    starts, ends = np.flatnonzero(~low[:-1] & low[1:]), np.flatnonzero(low[:-1] & ~low[1:])
    return "death" if len(starts) and (ends - starts).max() >= RUN else "arrival"


def scene(tok, dark, b, i):
    e = b
    while e < min(len(dark), b + SPAN) and not dark[e]:
        e += 1
    lo = b + SETTLE if e > b + SETTLE else b
    if e <= lo:
        return None
    x = np.asarray(tok[lo:e, i], np.float32).reshape(e - lo, -1, 64).mean((0, 1))
    return x / (np.linalg.norm(x) + 1e-6)


def left(tok, dark, a, i):
    s = a
    while s > max(0, a - SPAN) and not dark[s - 1]:
        s -= 1
    hi = a - SETTLE if a - SETTLE > s else a
    if hi <= s:
        return None
    x = np.asarray(tok[s:hi, i], np.float32).reshape(hi - s, -1, 64).mean((0, 1))
    return x / (np.linalg.norm(x) + 1e-6)


def stars(col):
    out, last, run, prev = [], None, 0, None
    for r in np.flatnonzero(col >= 0):
        run, prev = (run + 1 if col[r] == prev else 1), col[r]
        if run == STABLE:
            if last is not None and prev > last:
                out.append(int(r) - STABLE + 1)
            last = prev
    return out


def own(count, flag, tok, i, c, cap=None, dark=None):
    R, lives = len(count), count[:, i, 2]
    dark = (count[:, i] == -1).all(-1) if dark is None else dark[:, i]
    fs = fades(dark)
    ev = [{"start": a, "end": b, "kind": kind(lives, a, b, fs[k + 1][0] if k + 1 < len(fs) else R)} for k, (a, b) in enumerate(fs)]
    cuts = sorted({x["end"] for x in ev if x["kind"] == "death"} | {int(r) for r in np.flatnonzero(flag[:, i] & 1) if r > 0})
    bounds = [0] + [r for r in cuts if 0 < r < R] + [R]
    lives_ = list(zip(bounds[:-1], bounds[1:]))
    for s, e in lives_:
        light = np.flatnonzero(~dark[s:e])
        v = scene(tok, dark, s + int(light[0]), i) if len(light) else None
        visited, paid = [v] if v is not None else [], 0
        for x in ev:
            if not s <= x["start"] < e:
                continue
            g = left(tok, dark, x["start"], i) if LEFT else None
            if g is not None:
                visited.append(g)
            if x["kind"] != "arrival" or not s <= x["end"] < e:
                continue
            f = scene(tok, dark, x["end"], i)
            x["life"], x["new"] = (s, e), f is not None and all(1 - float(f @ u) > c for u in visited)
            if x["new"]:
                visited.append(f)
                if cap is None or paid < cap:
                    x["paid"], paid = True, paid + 1
    return ev, lives_, stars(count[:, i, 1])


def otsu(d, bins=256):
    h, edges = np.histogram(d, bins)
    p, mid = h / h.sum(), (edges[:-1] + edges[1:]) / 2
    w, mu = np.cumsum(p), np.cumsum(p * mid)
    between = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    return float(edges[int(np.argmax(between[:-1])) + 1])


def otsu3(d, bins=256):
    h, edges = np.histogram(d, bins)
    p, mid = h / h.sum(), (edges[:-1] + edges[1:]) / 2
    W, M = np.cumsum(p), np.cumsum(p * mid)
    i, j = np.triu_indices(bins - 1, 1)
    w0, w1, w2 = W[i], W[j] - W[i], 1 - W[j]
    ok = (w0 > 0) & (w1 > 0) & (w2 > 0)
    m0, m1, m2 = M[i] / np.where(ok, w0, 1), (M[j] - M[i]) / np.where(ok, w1, 1), (M[-1] - M[j]) / np.where(ok, w2, 1)
    v = np.where(ok, w0 * (m0 - M[-1]) ** 2 + w1 * (m1 - M[-1]) ** 2 + w2 * (m2 - M[-1]) ** 2, -1)
    k = int(np.argmax(v))
    return float(edges[i[k] + 1]), float(edges[j[k] + 1])


def constant(stores):
    feats, where, kinds = [], [], collections.Counter()
    for S in stores:
        n, count, _, _, tok, dk = store(S)
        for i in range(n):
            dark, lives = dk[:, i], count[:, i, 2]
            fs = fades(dark)
            for j, (a, b) in enumerate(fs):
                k = kind(lives, a, b, fs[j + 1][0] if j + 1 < len(fs) else len(dark))
                kinds[k] += 1
                f = scene(tok, dark, b, i) if k == "arrival" else None
                if f is not None:
                    feats.append(f)
                    where.append((str(Path(S).parent), i, b))
    F = np.stack(feats)
    d = (1 - F @ F.T)[np.triu_indices(len(F), 1)]
    c, upper = otsu3(d)
    lead, group = [], []
    for f in F:
        j = next((j for j, u in enumerate(lead) if 1 - float(f @ u) <= c), None)
        if j is None:
            lead.append(f)
            j = len(lead) - 1
        group.append(j)
    sizes = collections.Counter(group)
    out = {"c": round(c, 4), "rule": "the lower threshold of three-class Otsu on the pooled pairwise cosine distances of own arrival scenes",
           "otsu3_upper": round(upper, 4), "otsu2": round(otsu(d), 4), "arrivals": len(F), "fades": dict(kinds), "pairs": int(len(d)),
           "distance_quantiles": dict(zip(("p1", "p5", "p25", "p50", "p75", "p95", "p99"), (round(float(q), 4) for q in np.percentile(d, [1, 5, 25, 50, 75, 95, 99])))),
           "histogram": np.histogram(d, 20, (0, max(1.0, float(d.max()))))[0].tolist(), "groups_at_c": sorted(sizes.values(), reverse=True)}
    rng, rows = np.random.default_rng(0), []
    for j, m in sizes.most_common(8):
        idx = [k for k, g in enumerate(group) if g == j]
        for k in sorted(rng.permutation(idx)[:4]):
            run, i, b = where[k]
            rows.append((run, i, (b + 10,), f"group {j} ({m} arrivals)"))
    return out, rows


def truth(D, i):
    lv, hp, act, st = D["level"][:, i].astype(int), D["health"][:, i].astype(int), D["action"][:, i].astype(np.int64), D["stars"][:, i].astype(int)
    v = np.flatnonzero(act != 0)
    hd = [int(t) for t in np.flatnonzero((hp[:-1] >= 0x100) & (hp[1:] < 0x100) & (act[1:] != 0)) + 1]
    rises = [int(t) for t in np.flatnonzero(st[1:] > st[:-1]) + 1]
    changes = [(int(v[j + 1]), int(lv[v[j]]), int(lv[v[j + 1]])) for j in np.flatnonzero(lv[v][1:] != lv[v][:-1])]
    exits = [t for t, a, b in changes if a not in HUBS and b in HUBS and not any(0 <= t - r <= EXIT for r in rises) and not any(0 <= t - h <= 2 * DEATH_LAG for h in hd)]
    s = stage(lv, D["pos"][:, i])
    rooms = [int(v[j + 1]) for j in np.flatnonzero((lv[v][1:] == 6) & (lv[v][:-1] == 6) & (s[v][:-1] == 2) & (s[v][1:] == 3))]
    return {"health": hd, "exits": exits, "changes": changes, "rooms": rooms, "rises": rises, "valid": v, "level": lv}


def level_after(T, t):
    j = np.searchsorted(T["valid"], t)
    return int(T["level"][T["valid"][j]]) if j < len(T["valid"]) and T["valid"][j] - t <= 100 else None


def score(runs, c, cap=None, lives=None):
    tot, kinds, sheets, offsets, per = collections.Counter(), collections.Counter(), collections.defaultdict(list), [], []
    for run in runs:
        S = next(p for p in (Path(run) / "store", Path(run) / "run" / "store") if p.exists())
        n, count, tick, flag, tok, dark = store(S)
        D = telemetry(S.parent)
        fs = sorted(glob.glob(str(S.parent / "telem" / "t*.npz")))
        assert int(Path(fs[0]).stem[1:]) == 0 and int(tick[0, 0]) == 0
        D["stars"] = np.concatenate([np.load(f)["stars"] for f in fs])[:len(D["level"])]
        R = min(len(count), len(D["level"]))
        count, tick, flag, tok, dark = count[:R], tick[:R], flag[:R], tok[:R], dark[:R]
        assert (tick == np.arange(R)[:, None]).all()
        bodies = range(n) if lives is None else sorted(lives[str(run)])
        here = collections.Counter(body_hours=len(bodies) * R / 36000)
        for i in bodies:
            if lives is not None and lives[str(run)][i] is not None:
                count[:, i, 2] = lives[str(run)][i][:R]
            ev, lives_, rises = own(count, flag, tok, i, c, cap, dark)
            T = truth({k: v[:R] for k, v in D.items()}, i)
            deaths = [("health", t) for t in T["health"]] + [("exit", t) for t in T["exits"]]
            here["fades"] += len(ev)
            here.update(f"fades_{x['kind']}" for x in ev)
            for t, a, b in T["changes"]:
                m = [x for x in ev if x["start"] - MATCH <= t <= x["end"] + MATCH]
                died = any(0 <= t - h <= 2 * DEATH_LAG for h in T["health"]) or t in T["exits"]
                kinds[(a, b, bool(m))] += 1
                here["changes"] += 1
                here["changes_faded"] += bool(m)
                if not died:
                    here["changes_alive"] += 1
                    here["changes_alive_called_arrival"] += any(x["kind"] == "arrival" for x in m)
            for t in T["rooms"]:
                here["lobby_to_painting_room"] += 1
                here["lobby_to_painting_room_faded"] += any(x["start"] - MATCH <= t <= x["end"] + MATCH for x in ev)
            for how, t in deaths:
                m = [x for x in ev if (t <= x["start"] <= t + DEATH_LAG if how == "health" else x["start"] - MATCH <= t <= x["end"] + MATCH)]
                x = m[0] if m else None
                here[f"deaths_{how}"] += 1
                if x is not None:
                    ref = reference(count[:, i, 2], x["start"])
                    here[f"deaths_from_{ref}"] += 1
                    here[f"deaths_from_{ref}_called_death"] += x["kind"] == "death"
                here[f"deaths_{how}_faded"] += x is not None
                here[f"deaths_{how}_called_death"] += x is not None and x["kind"] == "death"
                here[f"deaths_{how}_called_unread"] += x is not None and x["kind"] == "unread"
                here[f"deaths_{how}_paid_as_arrival"] += x is not None and bool(x.get("paid"))
                if x is not None:
                    x["true_death"] = how
                    if how == "health":
                        offsets.append(x["start"] - t)
                    sheets["deaths"].append((str(S.parent), i, (t - 20, x["start"], x["end"] + 5, x["end"] + 25), f"{how} death at {t}; fade {x['start']}-{x['end']} called {x['kind']}{' PAID' if x.get('paid') else ''}"))
            for x in ev:
                at_change = any(x["start"] - MATCH <= t <= x["end"] + MATCH for t, _, _ in T["changes"])
                if x["kind"] == "death":
                    here["own_deaths"] += 1
                    here["own_deaths_true"] += "true_death" in x
                    if "true_death" not in x:
                        sheets["false_deaths"].append((str(S.parent), i, (x["start"] - 20, x["start"], x["end"] + 5, x["end"] + 25), f"own death, no true death; fade {x['start']}-{x['end']}"))
                elif x["kind"] == "arrival":
                    here["own_arrivals"] += 1
                    here["own_arrivals_at_a_level_change"] += at_change and "true_death" not in x
                    here["own_arrivals_at_a_true_death"] += "true_death" in x
                    if not at_change and "true_death" not in x:
                        sheets["other_arrivals"].append((str(S.parent), i, (x["start"] - 20, x["start"], x["end"] + 5, x["end"] + 25), f"own arrival, no level change; fade {x['start']}-{x['end']}{' PAID' if x.get('paid') else ''}"))
            for s, e in lives_:
                light = np.flatnonzero(~dark[s:e, i])
                seen = {level_after(T, s + int(light[0]))} if len(light) else set()
                for x in sorted((x for x in ev if x.get("life") == (s, e)), key=lambda x: x["start"]):
                    L = level_after(T, x["end"] + SETTLE)
                    if L is None:
                        here["arrivals_no_game_view"] += 1
                        continue
                    fresh = L not in seen
                    here["arrivals_scored"] += 1
                    here["paid"] += bool(x.get("paid"))
                    here["leak"] += bool(x.get("paid")) and not fresh
                    if x.get("paid") and not fresh:
                        sheets["leaks"].append((str(S.parent), i, (x["start"] - 20, x["start"], x["end"] + 5, x["end"] + 25), f"paid arrival at level {L}, seen this life; fade {x['start']}-{x['end']}"))
                    here["fresh"] += fresh
                    here["miss"] += fresh and not x.get("paid")
                    here["miss_scene"] += fresh and not x["new"]
                    seen.add(L)
            for r in rises:
                here["own_star_rises"] += 1
                here["false_star_rises"] += not any(abs(r - t) <= 100 for t in T["rises"])
            here["true_star_rises"] += len(T["rises"])
        per.append({"run": str(S.parent), **{k: round(v, 1) if k == "body_hours" else v for k, v in here.items()}})
        tot.update(here)
    pct = lambda a, b: None if not tot[b] else round(tot[a] / tot[b], 4)
    out = {"runs": [str(r) for r in runs], "c": c, "cap": cap, "body_hours": round(tot["body_hours"], 1),
           "level_changes_faded": pct("changes_faded", "changes"),
           "arrival_recall": pct("changes_alive_called_arrival", "changes_alive"),
           "arrival_precision": pct("own_arrivals_at_a_level_change", "own_arrivals"),
           "death_recall_health": pct("deaths_health_called_death", "deaths_health"),
           "death_recall_exit": pct("deaths_exit_called_death", "deaths_exit"),
           "death_precision": pct("own_deaths_true", "own_deaths"),
           "deaths_paid_as_arrivals": tot["deaths_health_paid_as_arrival"] + tot["deaths_exit_paid_as_arrival"],
           "leak": pct("leak", "paid"), "miss": pct("miss", "fresh"), "miss_by_scene_rule": pct("miss_scene", "fresh"),
           "lobby_to_painting_room_faded": pct("lobby_to_painting_room_faded", "lobby_to_painting_room"),
           "false_star_rises": tot["false_star_rises"], "own_star_rises": tot["own_star_rises"], "true_star_rises": tot["true_star_rises"],
           "fade_start_minus_health_death": [int(q) for q in np.percentile(offsets, [0, 5, 50, 95, 100])] if offsets else None,
           "counts": {k: (round(v, 1) if k == "body_hours" else v) for k, v in sorted(tot.items())},
           "transitions": sorted(([a, b, int(f), m] for (a, b, f), m in kinds.items()), key=lambda r: -r[3]), "per_run": per}
    return out, sheets


def frame(run, i, t, cache):
    key = (str(run), i)
    if key not in cache:
        cache[key] = []
        files = glob.glob(str(Path(run) / "episodes" / f"e{i:02d}_*.npz")) + glob.glob(str(Path(run) / "now" / f"e{i:02d}_open_*.npz"))
        for f in sorted(files):
            with np.load(f, allow_pickle=True) as z:
                tk = [z[k] for k in ("tick", "film_tick") if k in z.files and len(z[k])]
            if tk:
                cache[key].append((min(int(x.min()) for x in tk), max(int(x.max()) for x in tk), f))
    for lo, hi, f in cache[key]:
        if not lo - 5 <= t <= hi + 5:
            continue
        if cache.get("file") != f:
            z = np.load(f, allow_pickle=True)
            cache["file"], cache["data"] = f, {k: z[k] for k in ("film_tick", "film_jpg", "film_off", "tick", "jpg", "off") if k in z.files}
        z = cache["data"]
        for tk, jp, off, tol in (("film_tick", "film_jpg", "film_off", 0), ("tick", "jpg", "off", 5)):
            if tk in z and len(z[tk]):
                j = int(np.argmin(np.abs(z[tk].astype(int) - t)))
                if abs(int(z[tk][j]) - t) <= tol:
                    return Image.open(io.BytesIO(z[jp][z[off][j]:z[off][j + 1]].tobytes())).convert("RGB"), int(z[tk][j])
    return None, None


def film(rows, path, k=12, seed=0, cols=4):
    pick = rows if k is None else [rows[j] for j in sorted(np.random.default_rng(seed).permutation(len(rows))[:k])]
    cells = [(run, i, t, caption if j == 0 else "") for run, i, ticks, caption in pick for j, t in enumerate(ticks)]
    W, H, L = 320, 240, 14
    img = Image.new("RGB", (cols * W, max(1, -(-len(cells) // cols)) * (H + 2 * L)))
    d, cache = ImageDraw.Draw(img), {}
    for c, (run, i, t, caption) in enumerate(cells):
        x, y = (c % cols) * W, (c // cols) * (H + 2 * L)
        im, shown = frame(run, i, t, cache)
        if caption:
            d.text((x + 2, y + 1), f"{Path(run).parent.name}/{Path(run).name} b{i}: {caption}", fill=(255, 255, 0))
        if im is not None:
            img.paste(im.resize((W, H)), (x, y + L))
        d.text((x + 2, y + L + H + 1), f"tick {shown if shown is not None else 'none'} (wanted {t})", fill=(255, 255, 255))
    img.save(path, quality=85)


def main():
    p = argparse.ArgumentParser(description="Q2 C0'-b: the declared own-sense rules on stored count columns; 'constant' reads own stores only, 'score' then opens telemetry (evaluation only)")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("constant")
    q.add_argument("stores", nargs="+")
    q.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("runs", nargs="+")
    s.add_argument("--c", type=float, required=True)
    s.add_argument("--out", required=True)
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.cmd == "constant":
        out, rows = constant(a.stores)
        (Path(a.out) / "constant.json").write_text(json.dumps(out, indent=1))
        film(rows, Path(a.out) / "groups_sheet.jpg", k=None, cols=4)
        print(json.dumps(out))
        return
    for cap in (None, 2):
        out, sheets = score(a.runs, a.c, cap)
        tag = "" if cap is None else f"_cap{cap}"
        (Path(a.out) / f"senses{tag}.json").write_text(json.dumps(out, indent=1))
        print(json.dumps({k: v for k, v in out.items() if k not in ("transitions", "per_run", "counts")}))
        if cap is None:
            for name, rows in sheets.items():
                film(rows, Path(a.out) / f"{name}_sheet.jpg")
            print(json.dumps({name: len(rows) for name, rows in sheets.items()}))


if __name__ == "__main__":
    main()
