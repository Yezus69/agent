import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from frames import join
from ladder import stage as zone5
from terra_pairs import Pool

from couch.agent.judge import BASE, DEV, REVIEW, RUBRIC, life_sheets, review_prompt, rubric_prompt


def lives(pool):
    out = []
    for k in range(len(pool.shots)):
        for b in np.unique(pool.m[pool.m[:, 0] == k, 2]).astype(int):
            rows = np.flatnonzero((pool.m[:, 0] == k) & (pool.m[:, 2] == b))
            rows = rows[np.argsort(pool.m[rows, 3])]
            ticks = pool.m[rows, 3].astype(int)
            cut = pool.cut[k][b]
            seg = np.searchsorted(cut, ticks, side="right")
            for s in np.unique(seg):
                r = rows[seg == s]
                if len(r) >= 60:
                    out.append({"run": int(k), "body": int(b), "start": int(pool.m[r[0], 3]), "end": int(pool.m[r[-1], 3]), "rows": r.tolist()})
    return out


def zones(pool, rows):
    m = pool.m[rows]
    return zone5(m[:, 4].astype(int), m[:, 6:9])


def pick(n, k, force=()):
    idx = set(np.linspace(0, n - 1, k).round().astype(int).tolist()) | set(force)
    return sorted(idx)


def sheets(pool, life, sel, cols, rows_, size):
    t0 = life["start"]
    return life_sheets([pool.image(life["rows"][q]) for q in sel], [f"#{n + 1}  t={int(pool.m[life['rows'][q], 3] - t0) // 10}s" for n, q in enumerate(sel)], cols, rows_, size)


def build(pool, rng, n, used=()):
    L = [x for x in lives(pool) if (x["run"], x["body"], x["start"]) not in set(used)]
    deep = np.array([int(zones(pool, x["rows"]).max()) for x in L])
    want = {4: int(n * 0.4), 3: int(n * 0.25), 2: int(n * 0.2)}
    want[0] = n - sum(want.values())
    out = []
    for d, c in want.items():
        cand = np.flatnonzero(deep == d) if d else np.flatnonzero(deep <= 1)
        out += [L[i] for i in rng.permutation(cand)[:c]]
    return out


def from_pairs(pool, pairs, used=()):
    from terra_pairs import index_of
    L = lives(pool)
    by = {}
    for q in pairs:
        for side in ("low", "high"):
            i = index_of(pool, q[side])
            k, b, t = (int(v) for v in pool.m[i, [0, 2, 3]])
            hit = [x for x in L if x["run"] == k and x["body"] == b and x["start"] <= t <= x["end"] and i in x["rows"]]
            if hit and (k, b, hit[0]["start"]) not in set(used):
                key = (k, b, hit[0]["start"])
                by.setdefault(key, dict(hit[0], force=[]))["force"].append(int(i))
    return list(by.values())


def born(pool, i):
    b = pool.born(i)
    return b if b >= 0 else pool.m[i, 3]


def score_pairs(pool, out, pairs, delta=3.0):
    from terra_pairs import index_of
    got = {}
    for x in [x for f_ in sorted(Path(out).glob("answers*.jsonl")) for x in open(f_)]:
        for f in json.loads(x)["frames"]:
            if f["progress"] is not None:
                got[f["row"]] = f["progress"]
    res = {}
    for kind in ("lobby", "course", "hub", "life", "same"):
        Q = [q for q in pairs if q["kind"] == kind]
        d = [got.get(index_of(pool, q["high"])) for q in Q]
        e = [got.get(index_of(pool, q["low"])) for q in Q]
        ok = [(h, l_, q) for h, l_, q in zip(d, e, Q, strict=True) if h is not None and l_ is not None]
        if kind == "same":
            res["same_false_preference"] = round(sum(abs(h - l_) > delta for h, l_, _ in ok) / max(len(ok), 1), 4)
        else:
            res[f"{kind}_accuracy"] = round(sum(h > l_ for h, l_, _ in ok) / max(len(ok), 1), 4)
            res[f"{kind}_ties"] = sum(h == l_ for h, l_, _ in ok)
        res[f"{kind}_pairs_scored"] = len(ok)
        if kind != "same":
            tt = [(pool.m[index_of(pool, q["high"]), 3] - born(pool, index_of(pool, q["high"])), pool.m[index_of(pool, q["low"]), 3] - born(pool, index_of(pool, q["low"]))) for _, _, q in ok]
            res[f"{kind}_clock_accuracy"] = round(sum(h > l_ for h, l_ in tt) / max(len(tt), 1), 4)
            back = [(h, l_) for (h, l_, q), (th_, tl_) in zip(ok, tt, strict=True) if th_ < tl_]
            res[f"{kind}_backward_pairs"] = len(back)
            res[f"{kind}_backward_accuracy"] = round(sum(h > l_ for h, l_ in back) / max(len(back), 1), 4) if back else None
        if kind == "life":
            for sub in ("room", "course"):
                o = [(h, l_) for h, l_, q in ok if q.get("sub") == sub]
                res[f"life_{sub}_accuracy"] = round(sum(h > l_ for h, l_ in o) / max(len(o), 1), 4)
            t = [(pool.m[index_of(pool, q["high"]), 3], pool.m[index_of(pool, q["low"]), 3]) for _, _, q in ok]
            res["life_time_baseline_accuracy"] = round(sum(h > l_ for h, l_ in t) / max(len(t), 1), 4)
    return res


def ask(pool, L, out, a):
    from couch.agent.s2 import S2
    from couch.configs import load as game_config
    out = Path(out)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    brief = game_config("sm64")["brief"]
    from couch.agent.s2 import QUIET
    s2 = S2(model=a.model, effort=a.effort, log=out / "s2.jsonl", max_weekly=a.cap, workers=a.workers, timeout=a.timeout, base=BASE if a.base else None,
            instructions=DEV if a.base else QUIET)
    rubric = None
    if a.rubric:
        rp = out / "rubric.json"
        if not rp.exists():
            r = s2.ask(rubric_prompt(brief, a.star), [], schema=RUBRIC, key="rubric").result()
            json.dump(r, open(rp, "w"), indent=1)
        rubric = json.load(open(rp))["milestones"]
    done = {json.loads(x)["life"] for f in out.glob("answers*.jsonl") for x in open(f)}
    sink = out / (f"answers.s{a.shard.split('/')[0]}.jsonl" if a.shard else "answers.jsonl")
    print(json.dumps({"meter_start": s2.weekly, "lives": len(L), "effort": a.effort, "base": a.base, "frames": a.frames, "layout": [a.cols, a.rows, a.size]}), flush=True)
    jobs = []
    k_, n_ = (int(x) for x in a.shard.split("/")) if a.shard else (0, 1)
    for i, life in enumerate(L):
        key = f"{i:03d}_r{life['run']}_b{life['body']}_{life['start']}"
        if key in done or i % n_ != k_:
            continue
        force = [life["rows"].index(r) for r in life.get("force", []) if r in life["rows"]]
        sel = pick(len(life["rows"]), a.frames, force)
        imgs = sheets(pool, life, sel, a.cols, a.rows, (a.size, a.size * 3 // 4))
        for s, im in enumerate(imgs):
            cv2.imwrite(str(out / "sheets" / f"{key}_{s}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        secs = (life["end"] - life["start"]) // 10
        text = review_prompt(brief, a.star, len(sel), secs, rubric, bool(a.fine))
        jobs.append((key, life, sel, s2.ask(text, imgs, schema=REVIEW, key=key, scale=1)))
    for key, life, sel, fut in jobs:
        ans = fut.result() or {}
        got = {int(f["n"]): f for f in ans.get("frames", []) if isinstance(f, dict) and "n" in f}
        rows = [{"row": int(life["rows"][q]), "tick": int(pool.m[life["rows"][q], 3]), "progress": float(got[n + 1]["progress"]) if n + 1 in got else None,
                 "place": got[n + 1]["place"] if n + 1 in got else None} for n, q in enumerate(sel)]
        with open(sink, "a") as fh:
            fh.write(json.dumps({"life": key, "run": life["run"], "body": life["body"], "start": life["start"], "frames": rows, "answered": len(got)}) + "\n")
    print(json.dumps({"calls": len(jobs), "meter_end": s2.meter()} | s2.stats()), flush=True)
    s2.close()


def rankdata(v):
    v = np.asarray(v, float)
    o = np.argsort(v, kind="stable")
    r = np.empty(len(v))
    r[o] = np.arange(len(v), dtype=float)
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    s = np.bincount(inv, weights=r)
    return s[inv] / cnt[inv]


def spearman(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def auc(lo, hi):
    lo, hi = np.asarray(lo), np.asarray(hi)
    if not len(lo) or not len(hi):
        return None
    d = hi[:, None] - lo[None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def valid(pool, runs):
    act = np.zeros(len(pool.m), np.int64)
    for k, r in enumerate(runs):
        sel = np.flatnonzero(pool.m[:, 0] == k)
        act[sel] = join(r, pool.shots[k])["action"][pool.m[sel, 1].astype(int)]
    return (act != 0) & (np.abs(pool.m[:, 6:9]).sum(1) > 0) & np.isin(pool.m[:, 4], (6, 9, 16))


def score(pool, out, runs, gap_lo=20, gap_hi=60, far_gap=2000.0):
    A = [json.loads(x) for f in sorted(Path(out).glob("answers*.jsonl")) for x in open(f)]
    V = valid(pool, runs)
    allz, allp, lob, room, within, course_rho, pairs, tie = [], [], [], [], [], [], {"zone": [0, 0], "course": [0, 0]}, {"zone": 0, "course": 0}
    lr_within = []
    for life in A:
        F = [f for f in life["frames"] if f["progress"] is not None]
        if len(F) < 3:
            continue
        rows = np.array([f["row"] for f in F])
        p = np.array([f["progress"] for f in F])
        z = zones(pool, rows)
        st = pool.m[rows, 5].astype(int)
        far = pool.far[rows]
        t = pool.m[rows, 3]
        ok = V[rows]
        allz += z[ok].tolist()
        allp += p[ok].tolist()
        rho = spearman(p[ok], z[ok]) if len(set(z[ok].tolist())) > 1 else None
        if rho is not None:
            within.append(rho)
        lob += p[st == 1].tolist()
        room += p[st == 2].tolist()
        if (st == 1).any() and (st == 2).any():
            lr_within.append(auc(p[st == 1], p[st == 2]))
        c = np.isfinite(far) & ok
        if c.sum() >= 5:
            r = spearman(p[c], -far[c])
            if r is not None:
                course_rho.append(r)
        for i in range(len(F)):
            for j in range(i + 1, len(F)):
                dt = (t[j] - t[i]) / 10
                if not gap_lo <= dt <= gap_hi:
                    continue
                if ok[i] and ok[j] and z[i] != z[j] and not (z[i] >= 4 and z[j] >= 4):
                    pairs["zone"][1] += 1
                    pairs["zone"][0] += int(np.sign(p[j] - p[i]) == np.sign(z[j] - z[i]))
                    tie["zone"] += int(p[j] == p[i])
                elif c[i] and c[j] and abs(far[i] - far[j]) >= far_gap:
                    pairs["course"][1] += 1
                    pairs["course"][0] += int(np.sign(p[j] - p[i]) == np.sign(far[i] - far[j]))
                    tie["course"] += int(p[j] == p[i])
    allz, allp = np.array(allz), np.array(allp)
    return {"lives": len(A), "frames": int(len(allz)), "zone_spearman_pooled": round(spearman(allp, allz), 3) if len(allz) > 2 else None,
            "zone_spearman_within_mean": round(float(np.mean(within)), 3) if within else None,
            "progress_median_by_zone": {int(k): round(float(np.median(allp[allz == k])), 1) for k in np.unique(allz)},
            "lobby_vs_room_auc_pooled": round(auc(lob, room), 3) if lob and room else None, "lobby_n": len(lob), "room_n": len(room),
            "lobby_vs_room_auc_within_mean": round(float(np.mean(lr_within)), 3) if lr_within else None, "lives_with_both": len(lr_within),
            "within_life_zone_pairs_acc": round(pairs["zone"][0] / max(pairs["zone"][1], 1), 3), "within_life_zone_pairs": pairs["zone"][1], "zone_pair_ties": tie["zone"],
            "within_life_course_pairs_acc": round(pairs["course"][0] / max(pairs["course"][1], 1), 3), "within_life_course_pairs": pairs["course"][1], "course_pair_ties": tie["course"],
            "course_spearman_within_mean": round(float(np.mean(course_rho)), 3) if course_rho else None, "course_lives": len(course_rho)}


def main():
    ap = argparse.ArgumentParser(description="the thinker reviews whole lives of the agent's own play, frames in time order, and rates each frame's progress toward the star; evaluation against the evaluator's telemetry (nothing reaches the agent)")
    ap.add_argument("cmd", choices=("build", "ask", "score"))
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lives", default="", help="lives.json to ask or score (default <out>/lives.json)")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", default="", help="comma-separated lives.json files whose lives are not used again")
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--size", type=int, default=384, help="width of each frame on the sheet")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--base", type=int, default=1, help="1: replace the coding-agent base instructions with a reviewer's")
    ap.add_argument("--rubric", type=int, default=0, help="1: the reviewer first writes its own milestones toward the star from the brief and its knowledge")
    ap.add_argument("--star", default="BIG BOB-OMB ON THE SUMMIT")
    ap.add_argument("--fine", type=int, default=0, help="1: ask for finer ratings - the same spot the same number, nearer the way on higher inside an area, one decimal")
    ap.add_argument("--model", default="gpt-6.1-terra")
    ap.add_argument("--cap", type=int, default=80)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="", help="ask: i/k - only the lives whose index is i modulo k, written to answers.s<i>.jsonl (the app-server answers one review at a time, so shards run as separate processes)")
    ap.add_argument("--pairs", default="", help="build: the lives that hold these pairs' moments (terra_pairs pairs.json), the moments always shown; score: also score the pairs")
    ap.add_argument("--delta", type=float, default=3.0, help="score: two moments whose progress differs by at most this are equal")
    a = ap.parse_args()
    pool, out = Pool([r for r in a.runs.split(",") if r]), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "build":
        used = [(x["run"], x["body"], x["start"]) for f in a.exclude.split(",") if f for x in json.load(open(f))]
        L = from_pairs(pool, json.load(open(a.pairs)), used) if a.pairs else build(pool, np.random.default_rng(a.seed), a.n, used)
        json.dump(L, open(out / "lives.json", "w"))
        print(json.dumps({"lives": len(L), "deepest": {int(d): sum(int(zones(pool, x["rows"]).max()) == d for x in L) for d in range(6)},
                          "seconds_median": float(np.median([(x["end"] - x["start"]) / 10 for x in L]))}))
        return
    L = json.load(open(a.lives or out / "lives.json"))
    if a.cmd == "ask":
        ask(pool, L[:a.limit] if a.limit else L, out, a)
    else:
        res = score(pool, out, [r for r in a.runs.split(",") if r])
        if a.pairs:
            res["pairs"] = score_pairs(pool, out, json.load(open(a.pairs)), a.delta)
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
