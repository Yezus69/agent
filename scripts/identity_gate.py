import argparse
import collections
import glob
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.chain import load
from couch.agent.loop import JUDGE, LEAD, PAD, RELS, SCHEMA, SHOTS, identity, marked
from couch.agent.verify import LUNA_BASE
from couch.perception.entities import REC, SLOTS

POST, TOP, LEVEL, NEAR, DEEP, FOV = np.array([260.0, 1920.0]), 940.0, 9, 900.0, 3000.0, 45.0
NAME = ("This is one frame of a video game. A magenta rectangle marks one candidate object. The named object is: \"{phrase}\".{context} target_visible: is the named object itself visible anywhere in the frame? "
        "A different object (a platform, block, pillar, bar, rock, tree, fence, sign or wall) is not it. marked: is the thing inside the magenta rectangle the named object itself, and not a similar-looking "
        "different object? Answer true only if you can see that it is.{instead}")
INSTEAD = " instead: if marked is false, name the object you see inside the rectangle; empty if marked is true."
V2S = {"type": "object", "properties": {"target_visible": {"type": "boolean"}, "marked": {"type": "boolean"}}, "required": ["target_visible", "marked"], "additionalProperties": False}
V3S = {"type": "object", "properties": {"target_visible": {"type": "boolean"}, "marked": {"type": "boolean"}, "instead": {"type": "string", "maxLength": 160}},
       "required": ["target_visible", "marked", "instead"], "additionalProperties": False}


def context(ents, eid):
    me = ents.get(eid) or {}
    alts = [a for a in me.get("alts") or [] if a]
    near = [x["phrase"] for k, x in ents.items() if k != eid and x.get("kind") != "avatar" and x["phrase"].lower() in str(me.get("phrase", "")).lower()]
    s = f" It is also described as: {', '.join(alts)}." if alts else ""
    if near:
        s += f" It belongs to the {near[0]} and stands next to it; answer marked true only if the {near[0]} or a part of it is visible near the rectangle."
    return s


def boxed(frame, b):
    f = np.ascontiguousarray(frame).copy()
    p = max(PAD, 0.3 * max(b[2], b[3]))
    cv2.rectangle(f, (int(round(b[0] - b[2] / 2 - p)), int(round(b[1] - b[3] / 2 - p))), (int(round(b[0] + b[2] / 2 + p)), int(round(b[1] + b[3] / 2 + p))), (255, 0, 255), 2)
    return f


def project(c, f, X, hw=(240, 320)):
    fw = (f - c) / max(np.linalg.norm(f - c), 1e-6)
    rt = np.cross(fw, [0.0, 1.0, 0.0])
    rt /= max(np.linalg.norm(rt), 1e-6)
    up, d = np.cross(rt, fw), X - c
    z, fl = d @ fw, (hw[0] / 2) / np.tan(np.radians(FOV / 2))
    return hw[1] / 2 + fl * (d @ rt) / max(z, 1e-3), hw[0] / 2 - fl * (d @ up) / max(z, 1e-3), z


class Telem:
    def __init__(self, run):
        zs = [np.load(f) for f in sorted(glob.glob(str(run / "telem" / "t*.npz")))]
        self.lev, self.pos, self.cam, self.foc = (np.concatenate([z[k] for z in zs]) for k in ("level", "pos", "cam", "focus"))

    def label(self, i, t, b, hw=(240, 320)):
        if t >= len(self.lev) or self.lev[t, i] != LEVEL:
            return {"d": None, "inview": False, "onbox": False, "real": False, "box_real": False}
        d = float(np.hypot(self.pos[t, i, 0] - POST[0], self.pos[t, i, 2] - POST[1]))
        pts = [project(self.cam[t, i], self.foc[t, i], np.array([POST[0], y, POST[1]]), hw) for y in (TOP - 140, TOP - 80, TOP - 20)]
        inview = any(z > 0 and 0 <= x < hw[1] and 0 <= y < hw[0] for x, y, z in pts)
        p = max(PAD, 0.3 * max(b[2], b[3]))
        onbox = any(0 < z <= DEEP and abs(x - b[0]) <= b[2] / 2 + p and abs(y - b[1]) <= b[3] / 2 + p for x, y, z in pts)
        return {"d": round(d), "inview": bool(inview), "onbox": bool(onbox), "real": bool(d <= NEAR and inview), "box_real": bool(d <= NEAR and onbox and inview)}


class Film:
    def __init__(self, run):
        self.files = collections.defaultdict(list)
        for f in sorted(glob.glob(str(run / "episodes" / "e*_*.npz"))):
            z = np.load(f)
            if len(z["tick"]):
                self.files[int(Path(f).name[1:3])].append((int(z["tick"][0]), int(z["tick"][-1]), f))
        self.cache = {}

    def get(self, b, t):
        for t0, t1, f in self.files[b]:
            if t0 <= t <= t1 + 10:
                if f not in self.cache:
                    z = np.load(f)
                    self.cache = {f: {k: z[k] for k in ("tick", "off", "jpg", "film_tick", "film_off", "film_jpg")}}
                z = self.cache[f]
                for tk, off, jp in ((z["film_tick"], z["film_off"], z["film_jpg"]), (z["tick"], z["off"], z["jpg"])):
                    if len(tk):
                        k = int(np.argmin(np.abs(tk - t)))
                        if abs(int(tk[k]) - t) <= 5:
                            return cv2.imdecode(jp[off[k]:off[k + 1]], cv2.IMREAD_COLOR)[..., ::-1], int(tk[k])
        return None, None


def wilson(k, n, z=1.645):
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


def sample(a, run, tel, chain):
    rows = [json.loads(l) for l in open(run / "events.jsonl")]
    rows = [r for r in rows if r.get("ask") == "identify" and r.get("identity") is not None and (run / "loop" / "shots" / (r["mid"].replace(":", "_") + ".npz")).exists()]
    for r in rows:
        r["tc"] = r["ticks"][0] + LEAD if r["why"] != "landing" else r["ticks"][0]
        r |= tel.label(r["env"], r["tc"], r["box"])
        r["stratum"] = "real" if r["real"] or r["box_real"] else "conf" if r["identity"] else "ref"
    N = collections.Counter(r["stratum"] for r in rows)
    pick = [r for r in rows if r["stratum"] in ("real", "conf")]
    rng, by = np.random.default_rng(a.seed), collections.defaultdict(list)
    for r in rows:
        if r["stratum"] == "ref":
            by[r["env"]].append(r)
    for v in by.values():
        rng.shuffle(v)
    left = a.n - len(pick)
    while left > 0 and any(by.values()):
        for b in sorted(by):
            if by[b] and left > 0:
                pick.append(by[b].pop())
                left -= 1
    n = collections.Counter(r["stratum"] for r in pick)
    for r in pick:
        r["w"], r["src"] = N[r["stratum"]] / n[r["stratum"]], "run"
    return pick, dict(N), dict(n)


def probes(a, run, tel, film, skip=(), tag="", per_track=3, space=3):
    E = np.memmap(run / "entities.bin", REC, "r").reshape(-1, tel.lev.shape[1], SLOTS)
    T = min(len(E), len(tel.lev))
    d = np.hypot(tel.pos[:T, :, 0] - POST[0], tel.pos[:T, :, 2] - POST[1])
    got, out = collections.defaultdict(list), []
    for t, i in np.argwhere((d <= NEAR) & (tel.lev[:T] == LEVEL)):
        t, i = int(t), int(i)
        if t < LEAD or any(i == j and abs(t - u) < 10 for j, u in skip):
            continue
        e = E[t, i]
        for k in np.flatnonzero((e["id"] == a.target) & (e["vis"] > 0) & (e["w"] > 0) & (e["h"] > 0)):
            b, born = [float(e[k][f]) for f in "xywh"], t - int(e[k]["age"])
            key = (i, int(k), born)
            if len(got[key]) >= per_track or any(abs(t - u) < space for u in got[key]) or not tel.label(i, t, b)["box_real"]:
                continue
            fr = [film.get(i, t - LEAD + s) for s in SHOTS]
            if any(f is None for f, _ in fr) or fr[2][1] != t:
                continue
            e0 = E[t - LEAD, i][k]
            b0 = [float(e0[f]) for f in "xywh"] if e0["id"] == a.target and t - LEAD - int(e0["age"]) == born else b
            got[key].append(t)
            out.append({"env": i, "tc": t, "box": [round(x, 1) for x in b], "box0": [round(x, 1) for x in b0], "hw": [240, 320], "track": [int(k), born], "src": "probe", "stratum": "probe", "w": 1.0,
                        "identity": None, "mid": f"{tag}{i}:p:{t}", "wid": "probe", "frames": [f for f, _ in fr], "exact": all(abs(u - (t - LEAD + s)) == 0 for (_, u), s in zip(fr, SHOTS))} | tel.label(i, t, b))
    return out


def shots(run, r):
    if "frames" in r:
        f = [np.ascontiguousarray(x) for x in r["frames"]]
        return [marked(f[0], r["box0"])] + f[1:], f[2]
    z = np.load(run / "loop" / "shots" / (r["mid"].replace(":", "_") + ".npz"))
    return list(z["frames"]), z["frames"][2]


def texts(chain, wps, eid, r):
    ents = {int(x["id"]): x for x in chain.get("entities") or []}
    who = next((x["phrase"] for x in ents.values() if x.get("kind") == "avatar"), "")
    w = next((w for w in wps if w["id"] == r.get("wid")), None) or next(w for w in wps if w["entity"] == eid)
    ph = ents[eid]["phrase"]
    v1 = JUDGE.format(who=f" ({who})" if who else "", expect=w["expect"], phrase=ph, rel=RELS.get(w["relation"], RELS["near"]), mark=1)
    v2 = NAME.format(phrase=ph, context="", instead="")
    v3 = NAME.format(phrase=ph, context=context(ents, eid), instead=INSTEAD)
    return {"V1": (v1, SCHEMA), "V2": (v2, V2S), "V3": (v3, V3S)}


def yes(v, ans, r):
    if not isinstance(ans, dict):
        return None
    if v == "V1":
        return identity(ans, r["box0"], r["hw"])
    return bool(ans.get("target_visible") and ans.get("marked")) if "marked" in ans else None


def score(res, variants, bodies, lab="box_real", B=2000, seed=0):
    rng, out = np.random.default_rng(seed), {}
    bl = sorted(bodies)
    for v in variants:
        rs = [x for x in res if x["env"] in bodies and x["ans"].get(v) is not None]
        pos = [x for x in rs if x[lab]]
        neg = [x for x in rs if x["src"] == "run" and not x[lab]]
        tp_run = sum(x["w"] for x in rs if x["src"] == "run" and x[lab] and x["ans"][v])
        fp = sum(x["w"] for x in neg if x["ans"][v])
        prec = tp_run / (tp_run + fp) if tp_run + fp > 0 else None
        rec_k, rec_n = sum(bool(x["ans"][v]) for x in pos), len(pos)
        bp, br = [], []
        for _ in range(B):
            bb = rng.choice(bl, len(bl))
            cnt = collections.Counter(bb)
            tp = sum(x["w"] * cnt[x["env"]] for x in rs if x["src"] == "run" and x[lab] and x["ans"][v])
            f = sum(x["w"] * cnt[x["env"]] for x in neg if x["ans"][v])
            k = sum(cnt[x["env"]] * bool(x["ans"][v]) for x in pos)
            nn = sum(cnt[x["env"]] for x in pos)
            if tp + f > 0:
                bp.append(tp / (tp + f))
            if nn:
                br.append(k / nn)
        out[v] = {"n": len(rs), "pos": rec_n, "pos_run": sum(x["src"] == "run" for x in pos), "neg_run": len(neg), "neg_run_w": round(sum(x["w"] for x in neg), 1),
                  "false_yes": sum(bool(x["ans"][v]) for x in neg), "false_yes_w": round(fp, 1), "precision": None if prec is None else round(prec, 3),
                  "precision_ci90": [round(float(np.percentile(bp, 5)), 3), round(float(np.percentile(bp, 95)), 3)] if bp else None,
                  "recall": round(rec_k / rec_n, 3) if rec_n else None, "recall_k": rec_k, "recall_ci90": [round(float(np.percentile(br, 5)), 3), round(float(np.percentile(br, 95)), 3)] if br else None,
                  "recall_wilson90": wilson(rec_k, rec_n), "false_yes_rate_w": round(fp / max(sum(x["w"] for x in neg), 1e-9), 4),
                  "by_stratum": {s: [sum(bool(x["ans"][v]) for x in rs if x["stratum"] == s), sum(x["stratum"] == s for x in rs)] for s in ("real", "conf", "ref", "probe")}}
    return out


def sheet(run, res, path, cols=6):
    tiles = []
    for r in res:
        _, f = shots(run, r)
        f = cv2.resize(boxed(f, r["box"]), (320, 240))
        cv2.putText(f, f"e{r['env']} t{r['tc']} {r['stratum']} d{r['d']} {'R' if r['box_real'] else 'F'} " + " ".join(f"{v}{'y' if a else 'n' if a is False else '?'}" for v, a in sorted(r.get("ans", {}).items())),
                    (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 0), 1)
        tiles.append(f)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[j:j + cols]) for j in range(0, len(tiles), cols)])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser(description="identity gate: re-ask the judge on a run's stored identify shots under prompt variants; telemetry scores only")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--envs", type=int, default=40)
    ap.add_argument("--target", type=int, default=3)
    ap.add_argument("--variants", default="V1,V2,V3")
    ap.add_argument("--model", default="gpt-6.1-sol")
    ap.add_argument("--flight", type=int, default=6)
    ap.add_argument("--probes", type=int, default=1)
    ap.add_argument("--extra", default="", help="more runs whose positives (detector tracks on the post) join the recall set only")
    ap.add_argument("--held", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry", type=int, default=0)
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    chain = json.loads((run / "chain.json").read_text())
    _, wps, _ = load(run / "chain.json", [], [25])
    tel, film = Telem(run), Film(run)
    pick, N, n = sample(a, run, tel, chain)
    pr = probes(a, run, tel, film, skip=[(r["env"], r["tc"]) for r in pick]) if a.probes else []
    for j, x in enumerate(r for r in a.extra.split(",") if r):
        xr = Path(x)
        pr += [r | {"run": str(xr), "env": 100 * (j + 1) + r["env"]} for r in probes(a, xr, Telem(xr), Film(xr), tag=f"x{j}:")]
    allr = pick + pr
    (out / "sample.json").write_text(json.dumps({"N": N, "n": n, "probes": len(pr), "rows": [{k: v for k, v in r.items() if k not in ("frames", "answer", "second")} for r in allr]}, default=str))
    print(json.dumps({"population": N, "sample": n, "probes": len(pr), "probe_bodies": dict(collections.Counter(r["env"] for r in pr))}), flush=True)
    variants = a.variants.split(",")
    cache = out / "answers.jsonl"
    done = {(x["v"], x["mid"]): x for x in map(json.loads, open(cache))} if cache.exists() else {}
    if not a.dry:
        from couch.agent.s2 import S2
        s2 = S2(model=a.model, effort="low", instructions="Answer only with the requested JSON.", base=LUNA_BASE, workers=a.flight, limit=a.flight, timeout=90.0, max_weekly=60, log=str(out / "s2.jsonl"))
        print(json.dumps({"weekly_before": s2.weekly}), flush=True)
        futs = []
        for r in allr:
            five, one = shots(run, r)
            r.setdefault("box0", r["box"])
            r.setdefault("hw", [240, 320])
            tx = texts(chain, wps, a.target, r)
            for v in variants:
                if (v, r["mid"]) in done:
                    continue
                frames = five if v == "V1" else [boxed(one, r["box"])]
                futs.append((v, r, time.time(), s2.ask(tx[v][0], frames, schema=tx[v][1], key=f"{v}:{r['mid']}", timeout=90.0)))
        with open(cache, "a") as fh:
            for j, (v, r, t0, f) in enumerate(futs):
                try:
                    ans = f.result(200)
                except Exception:
                    ans = None
                fh.write(json.dumps({"v": v, "mid": r["mid"], "answer": ans}) + "\n")
                fh.flush()
                done[(v, r["mid"])] = {"v": v, "mid": r["mid"], "answer": ans}
                if j % 50 == 0:
                    print(json.dumps({"done": j + 1, "of": len(futs)}), flush=True)
        s2.meter()
        print(json.dumps({"weekly_after": s2.weekly}), flush=True)
        s2.close()
    for r in allr:
        r.setdefault("box0", r["box"])
        r.setdefault("hw", [240, 320])
        r["ans"] = {v: yes(v, done[(v, r["mid"])]["answer"], r) for v in variants if (v, r["mid"]) in done}
        r["raw"] = {v: done[(v, r["mid"])]["answer"] for v in variants if (v, r["mid"]) in done}
    every = {r["env"] for r in allr} | set(range(a.envs))
    held = {b for b in every if b % 100 % 6 == a.held}
    train = every - held
    cost = collections.defaultdict(list)
    if (out / "s2.jsonl").exists():
        for x in map(json.loads, open(out / "s2.jsonl")):
            if x.get("tokens"):
                cost[x["key"].split(":")[0]].append((x["tokens"]["totalTokens"], x["secs"]))
    res = {"train": score(allr, variants, train), "held": score(allr, variants, held), "all": score(allr, variants, every),
           "task_label": {"train": score(allr, variants, train, "real"), "held": score(allr, variants, held, "real"), "all": score(allr, variants, every, "real")},
           "cost": {v: {"calls": len(c), "tokens_mean": round(float(np.mean([t for t, _ in c]))), "secs_p50": round(float(np.median([s for _, s in c])), 2)} for v, c in cost.items() if c},
           "population": N, "sample": n, "probes": len(pr), "held_bodies": sorted(held)}
    ok = [v for v in variants if (res["train"][v]["recall"] or 0) >= 0.5 and res["train"][v]["precision"] is not None]
    best = max(ok, key=lambda v: (res["train"][v]["precision"], res["train"][v]["recall"])) if ok else None
    h = res["held"].get(best) if best else None
    res["best_on_train"], res["adopt"] = best, bool(h and h["precision"] is not None and h["precision"] >= 0.90 and (h["recall"] or 0) >= 0.5)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    (out / "rows.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if k not in ("frames", "answer", "second")}, default=str) + "\n" for r in allr))
    for s in ("real", "conf", "probe"):
        rs = [r for r in allr if r["stratum"] == s]
        if rs:
            sheet(run, rs[:60], out / f"sheet_{s}.jpg")
    print(json.dumps({k: res[k] for k in ("best_on_train", "adopt", "cost")} | {"held": {v: {k: res["held"][v][k] for k in ("precision", "precision_ci90", "recall", "recall_k", "pos")} for v in variants}}), flush=True)


if __name__ == "__main__":
    main()
