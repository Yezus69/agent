import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.judge import ANSWER, prompt, sheet
from frames import Shots, join

STAGES = ("grounds", "castle", "painting room", "course")


def stage(level, pos):
    x, z = pos[:, 0], pos[:, 2]
    s = np.full(len(level), -1)
    s = np.where((level == 16) & (np.hypot(x, z + 3155) >= 1200), 0, s)
    s = np.where((level == 6) & (x > -2900), 1, s)
    s = np.where((level == 6) & (x < -3400), 2, s)
    return np.where(level == 9, 3, s)


def summit():
    from landings import Mesh
    m = Mesh.level(9)
    V = np.concatenate([m.a, m.b, m.c])
    return V[V[:, 1] > V[:, 1].max() - 300].mean(0)


class Pool:
    def __init__(self, runs, windows=False):
        from judge_boot import Windows
        self.shots, rows = [Shots(r) for r in runs], []
        self.wins = [Windows(r) for r in runs] if windows else None
        for k, (r, s) in enumerate(zip(runs, self.shots)):
            info = join(r, s)
            ok = info["ok"] & (info["action"] != 0) & (np.abs(info["pos"]).sum(-1) > 0)
            if windows:
                ok &= np.array([self.wins[k].ok(int(t)) for t in s.idx[:, 0]])
            st = np.where(ok, stage(info["level"], info["pos"]), -1)
            rows.append(np.column_stack([np.full(len(st), k), np.arange(len(st)), s.idx[:, 1], s.idx[:, 0], info["level"], st, info["pos"]]))
        self.m = np.concatenate(rows)
        self.at = {(int(k), int(b), int(t)): i for i, (k, b, t) in enumerate(self.m[:, [0, 2, 3]])}
        self.top = summit()
        self.far = np.where(self.m[:, 5] == 3, np.linalg.norm(self.m[:, 6:9] - self.top, axis=1), np.nan)
        self.dark = {}

    def image(self, i):
        k, j = int(self.m[i, 0]), int(self.m[i, 1])
        return self.shots[k].image(j)

    def lit(self, i):
        if i not in self.dark:
            lum = self.image(i)[::4, ::4].mean()
            self.dark[i] = bool(lum < 24 or lum > 250)
        return not self.dark[i]

    def moment(self, i, n):
        k, b, t = (int(v) for v in self.m[i, [0, 2, 3]])
        js = [self.at.get((k, b, t - 10 * d)) for d in range(n - 1, -1, -1)]
        return [self.image(j) if j is not None else np.zeros_like(self.image(i)) for j in js]

    def ref(self, i):
        k, j, b, t, lv, st, x, y, z = self.m[i]
        return {"run": int(k), "j": int(j), "body": int(b), "tick": int(t), "level": int(lv), "stage": STAGES[int(st)], "pos": [round(float(x)), round(float(y)), round(float(z))]} | (
            {"summit_dist": round(float(self.far[i]))} if np.isfinite(self.far[i]) else {})


def build(pool, rng, n_hub=100, n_course=100, n_same=100, gap=3000.0, near=300.0, exclude=()):
    st, pos, body = pool.m[:, 5].astype(int), pool.m[:, 6:9], pool.m[:, 2].astype(int)
    by = {s: rng.permutation(np.flatnonzero(st == s)) for s in range(4)}
    out, used = [], set(exclude)

    def draw(s):
        for i in by[s]:
            i = int(i)
            if i not in used and pool.lit(i):
                used.add(i)
                return i
        return None

    combos = [(a, b) for a in range(4) for b in range(a + 1, 4) if len(by[a]) and len(by[b])]
    for c in range(n_hub):
        lo, hi = combos[c % len(combos)]
        i, j = draw(lo), draw(hi)
        if i is not None and j is not None:
            out.append({"kind": "hub", "low": pool.ref(i), "high": pool.ref(j)})
    course, tries = [int(i) for i in by[3]], 0
    while sum(p["kind"] == "course" for p in out) < n_course and tries < 200000 and len(course) > 1:
        tries += 1
        i, j = (int(v) for v in rng.choice(course, 2, replace=False))
        if i in used or j in used or abs(pool.far[i] - pool.far[j]) < gap or not (pool.lit(i) and pool.lit(j)):
            continue
        lo, hi = (i, j) if pool.far[i] > pool.far[j] else (j, i)
        used |= {i, j}
        out.append({"kind": "course", "low": pool.ref(lo), "high": pool.ref(hi)})
    for s in rng.permutation(4).tolist() * (n_same // 4 + 1):
        if sum(p["kind"] == "same" for p in out) >= n_same:
            break
        cand = [int(i) for i in by[s][:4000] if int(i) not in used]
        hit = None
        for i in cand:
            d = np.linalg.norm(pos[cand] - pos[i], axis=1)
            js = [cand[k] for k in np.flatnonzero((d <= near) & (body[cand] != body[i]))]
            js = [j for j in js if j not in used and j != i]
            if js and pool.lit(i):
                j = next((j for j in js if pool.lit(j)), None)
                if j is not None:
                    hit = (i, j)
                    break
        if hit:
            used |= set(hit)
            out.append({"kind": "same", "low": pool.ref(hit[0]), "high": pool.ref(hit[1])})
    return out


def pair_sheet(pool, a, b, n=1):
    return sheet(pool.moment(a, n), pool.moment(b, n))


def index_of(pool, ref):
    return int(np.flatnonzero((pool.m[:, 0] == ref["run"]) & (pool.m[:, 1] == ref["j"]))[0])


def ask(pool, pairs, out, star, model, effort, cap, workers, n):
    from couch.agent.s2 import S2
    from couch.configs import load as game_config
    out = Path(out)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["key"] for x in open(out / "answers.jsonl")} if (out / "answers.jsonl").exists() else set()
    text = prompt(game_config("sm64")["brief"], star, n)
    (out / "prompt.txt").write_text(text)
    s2 = S2(model=model, effort=effort, log=out / "s2.jsonl", max_weekly=cap, workers=workers)
    print(json.dumps({"meter_start": s2.weekly, "context": n, "effort": effort}), flush=True)
    jobs = []
    for k, p in enumerate(pairs):
        lo, hi = index_of(pool, p["low"]), index_of(pool, p["high"])
        for order, (a, b) in (("lh", (lo, hi)), ("hl", (hi, lo))):
            key = f"{k:03d}_{order}"
            if key in done:
                continue
            img = pair_sheet(pool, a, b, n)
            cv2.imwrite(str(out / "sheets" / f"{key}.jpg"), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            jobs.append((key, k, order, time.time(), s2.ask(text, [img], schema=ANSWER, key=key, scale=1)))
    for key, k, order, t0, fut in jobs:
        ans = fut.result()
        row = {"key": key, "pair": k, "order": order, "kind": pairs[k]["kind"], "more": (ans or {}).get("more"), "why": (ans or {}).get("why")}
        with open(out / "answers.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
    print(json.dumps({"calls": len(jobs), "meter_end": s2.meter()} | s2.stats()), flush=True)
    s2.close()


def truth(order):
    return "B" if order == "lh" else "A"


def score(pairs, out):
    rows = [json.loads(x) for x in open(Path(out) / "answers.jsonl")]
    by = {}
    for r in rows:
        by.setdefault(r["pair"], {})[r["order"]] = r["more"]
    res = {}
    for kind in ("hub", "course"):
        rs = [r for r in rows if r["kind"] == kind and r["more"] is not None]
        res[f"{kind}_accuracy"] = round(sum(r["more"] == truth(r["order"]) for r in rs) / max(len(rs), 1), 4)
        res[f"{kind}_answers"] = len(rs)
        res[f"{kind}_equal"] = sum(r["more"] == "equal" for r in rs)
    rs = [r for r in rows if r["kind"] == "same" and r["more"] is not None]
    res["same_false_preference"], res["same_answers"] = round(sum(r["more"] != "equal" for r in rs) / max(len(rs), 1), 4), len(rs)
    flip = {"A": "B", "B": "A", "equal": "equal"}
    both = [v for v in by.values() if v.get("lh") is not None and v.get("hl") is not None]
    res["order_consistency"], res["pairs_both_orders"] = round(sum(v["lh"] == flip[v["hl"]] for v in both) / max(len(both), 1), 4), len(both)
    res["failed_calls"] = sum(r["more"] is None for r in rows)
    for kind in ("hub", "course", "same"):
        res[f"pairs_{kind}"] = sum(p["kind"] == kind for p in pairs)
    hub = {}
    for r in rows:
        if r["kind"] == "hub" and r["more"] is not None:
            p = pairs[r["pair"]]
            c = hub.setdefault(f"{p['low']['stage']} < {p['high']['stage']}", [0, 0])
            c[0] += r["more"] == truth(r["order"])
            c[1] += 1
    res["hub_by_stages"] = {k: f"{a}/{n}" for k, (a, n) in sorted(hub.items())}
    same = {}
    for r in rows:
        if r["kind"] == "same" and r["more"] is not None:
            c = same.setdefault(pairs[r["pair"]]["low"]["stage"], [0, 0])
            c[0] += r["more"] != "equal"
            c[1] += 1
    res["same_preferred_by_stage"] = {k: f"{a}/{n}" for k, (a, n) in sorted(same.items())}
    return res


def sense(pool, pairs, ckpt, device):
    from couch.agent.squirrel import load
    ag = load(ckpt, 1, device, learn=False, replay=False)

    def p(ref):
        x, a, f = pool.wins[ref["run"]](ref["tick"], ref["body"])
        return float(ag.progress(ag.window_feat(x[None], a[None], f[None]))[0])

    res, by = {}, {}
    for q in pairs:
        lo, hi = p(q["low"]), p(q["high"])
        by.setdefault(q["kind"], []).append(hi - lo)
        if q["kind"] == "hub":
            by.setdefault(f"hub {q['low']['stage']} < {q['high']['stage']}", []).append(hi - lo)
    for k, d in by.items():
        d = np.array(d)
        res[k] = {"pairs": len(d), "higher_scores_higher": round(float((d > 0).mean()), 4), "abs_gap_median": round(float(np.median(np.abs(d))), 4)}
    return res


def review(pool, pairs, out, n=24, seed=5):
    rows = [json.loads(x) for x in open(Path(out) / "answers.jsonl")]
    rng = np.random.default_rng(seed)
    pick = [rows[i] for i in rng.permutation(len(rows))[:n]]
    tiles = []
    for r in pick:
        img = cv2.imread(str(Path(out) / "sheets" / f"{r['key']}.jpg"))
        img = cv2.resize(img, (518, round(img.shape[0] * 518 / img.shape[1])), interpolation=cv2.INTER_AREA)
        strip = np.zeros((58, img.shape[1], 3), np.uint8)
        p = pairs[r["pair"]]
        lo, hi = p["low"], p["high"]
        cv2.putText(strip, f"{r['key']} {r['kind']}: said {r['more']}, truth {'equal' if r['kind'] == 'same' else truth(r['order'])}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        a, b = (lo, hi) if r["order"] == "lh" else (hi, lo)
        cv2.putText(strip, f"A {a['stage']} {a.get('summit_dist', '')}  B {b['stage']} {b.get('summit_dist', '')}", (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        why = (r["why"] or "")[:150]
        cv2.putText(strip, why[:75], (4, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(strip, why[75:], (4, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1, cv2.LINE_AA)
        tiles.append(np.concatenate([img, strip], 0))
    h = max(t.shape[0] for t in tiles)
    tiles = [np.concatenate([t, np.zeros((h - t.shape[0], t.shape[1], 3), np.uint8)], 0) for t in tiles]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 3)
    grid = np.concatenate([np.concatenate(tiles[i:i + 3], 1) for i in range(0, len(tiles), 3)], 0)
    cv2.imwrite(str(Path(out) / "review24.jpg"), grid)
    with open(Path(out) / "review24.json", "w") as fh:
        json.dump(pick, fh, indent=1)


def main():
    ap = argparse.ArgumentParser(description="Step 1 of the one-learner plan: gpt-6.1-terra judges which of two of the agent's own moments shows more progress; pairs and truth come from the evaluator's telemetry (evaluation only; nothing reaches the agent)")
    ap.add_argument("cmd", choices=("build", "ask", "review", "score", "sense"))
    ap.add_argument("--runs", required=True, help="comma-separated capture run dirs (frames/ and telem/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", default="", help="pairs.json to ask, review or score (default <out>/pairs.json)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", default="100,100,100", help="build: hub, course and same-progress pairs")
    ap.add_argument("--exclude", default="", help="build: comma-separated pairs.json files whose frames are not used again")
    ap.add_argument("--star", default="")
    ap.add_argument("--context", type=int, default=1, help="frames per moment shown to the judge (1 s apart, the moment last)")
    ap.add_argument("--model", default="gpt-6.1-terra")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--cap", type=int, default=80)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="ask: only the first this many pairs")
    ap.add_argument("--windows", type=int, default=0, help="1: use only frames whose observation windows are in the capture's saved replay (needed by sense)")
    ap.add_argument("--ckpt", default="", help="sense: the checkpoint whose progress sense ranks the pairs")
    ap.add_argument("--device", default="cuda:2")
    a = ap.parse_args()
    pool, out = Pool([r for r in a.runs.split(",") if r], windows=bool(a.windows or a.cmd == "sense")), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "build":
        ex = [index_of(pool, p[s]) for f in a.exclude.split(",") if f for p in json.load(open(f)) for s in ("low", "high")]
        pairs = build(pool, np.random.default_rng(a.seed), *(int(x) for x in a.n.split(",")), exclude=ex)
        json.dump(pairs, open(out / "pairs.json", "w"), indent=1)
        st = pool.m[:, 5].astype(int)
        print(json.dumps({"frames": len(pool.m), "excluded": len(ex), "summit": pool.top.round().tolist(), "by_stage": {s: int((st == k).sum()) for k, s in enumerate(STAGES)},
                          "pairs": {k: sum(p["kind"] == k for p in pairs) for k in ("hub", "course", "same")},
                          "hub_stages": {f"{x} < {y}": sum(p["kind"] == "hub" and p["low"]["stage"] == x and p["high"]["stage"] == y for p in pairs) for i, x in enumerate(STAGES) for y in STAGES[i + 1:]},
                          "same_stages": {s: sum(p["kind"] == "same" and p["low"]["stage"] == s for p in pairs) for s in STAGES},
                          "course_gap_median": float(np.median([p["low"]["summit_dist"] - p["high"]["summit_dist"] for p in pairs if p["kind"] == "course"])) if any(p["kind"] == "course" for p in pairs) else None}, indent=1))
        return
    pairs = json.load(open(a.pairs or out / "pairs.json"))
    if a.cmd == "ask":
        ask(pool, pairs[:a.limit] if a.limit else pairs, out, a.star, a.model, a.effort, a.cap, a.workers, a.context)
    elif a.cmd == "review":
        review(pool, pairs, out)
    elif a.cmd == "sense":
        print(json.dumps(sense(pool, pairs, a.ckpt, a.device), indent=1))
    else:
        print(json.dumps(score(pairs, out), indent=1))


if __name__ == "__main__":
    main()
