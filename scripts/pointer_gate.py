import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.player import FIND, GROUND
from couch.agent.s2 import Local
from couch.agent.student import load, step

STAKE = np.array([260.0, 973.0, 1920.0])
BINS = (0, 900, 2000, 3500)
W, H = 320, 240


def project(cam, foc, p, fov=45.0):
    f = foc - cam
    f = f / (np.linalg.norm(f) + 1e-9)
    r = np.cross(f, [0, 1, 0])
    r = r / (np.linalg.norm(r) + 1e-9)
    u = np.cross(r, f)
    v = p - cam
    zc = v @ f
    if zc <= 1:
        return None
    k = (H / 2) / np.tan(np.radians(fov / 2))
    return np.array([W / 2 + (v @ r) / zc * k, H / 2 - (v @ u) / zc * k])


def telem(run):
    parts = sorted(glob.glob(f"{run}/telem/t*.npz"))
    assert int(Path(parts[0]).stem[1:]) == 0
    return {k: np.concatenate([np.load(p)[k] for p in parts]) for k in ("level", "pos", "cam", "focus")}


class Film:
    def __init__(self, run, b):
        self.files = []
        for f in sorted(glob.glob(f"{run}/episodes/e{b:02d}_*.npz")):
            ft = np.load(f)["film_tick"]
            if len(ft):
                self.files.append((f, ft))

    def where(self, t):
        for f, ft in self.files:
            if ft[0] <= t <= ft[-1]:
                k = np.searchsorted(ft, t)
                if ft[k] == t:
                    return f, int(k)
        return None


def extract(rows, films):
    want, out = {}, {}
    for j, (run, b, t) in enumerate(r[:3] for r in rows):
        f, k = films[(run, b)].where(t)
        want.setdefault(f, []).append((j, k))
    for f, ks in want.items():
        z = np.load(f)
        off, jp = z["film_off"], z["film_jpg"]
        for j, k in ks:
            out[j] = cv2.cvtColor(cv2.imdecode(jp[off[k]:off[k + 1]], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return out


class Store:
    def __init__(self, run, n=40):
        root = Path(run) / "store"
        self.tick = np.memmap(root / "tick.bin", np.int64, "r").reshape(-1, n)
        rows = len(self.tick)
        self.tok = np.memmap(root / "tok.bin", np.int8, "r").reshape(-1, n, 15, 20, 64)[:rows]
        self.foot = np.memmap(root / "foot.bin", np.float16, "r").reshape(-1, n, 5)[:rows]
        self.row = {int(t): r for r, t in enumerate(self.tick[:, 0])}

    def get(self, b, t):
        rs = [self.row.get(t - k) for k in (2, 1, 0)]
        if any(r is None or self.tick[r, b] != t - k for r, k in zip(rs, (2, 1, 0))):
            return None
        return np.stack([self.tok[r, b] for r in rs]), np.stack([self.foot[r, b] for r in rs]).astype(np.float32)


def offset(T, S, bodies, rng, n=400):
    errs, ticks = {o: [] for o in range(-4, 5)}, np.array(list(S.row))
    for _ in range(n):
        b, t = int(rng.choice(bodies)), int(rng.choice(ticks))
        if t < 10 or t + 10 >= len(T["level"]) or T["level"][t, b] != 9 or not np.abs(T["pos"][t, b]).sum():
            continue
        g = S.get(b, t)
        if g is None or g[1][-1, 2] < 0.5:
            continue
        for o in errs:
            q = project(T["cam"][t + o, b], T["focus"][t + o, b], T["pos"][t + o, b].astype(np.float64))
            if q is not None:
                errs[o].append(float(np.hypot(*(q - g[1][-1, :2]))))
    med = {o: float(np.median(v)) if v else 1e9 for o, v in errs.items()}
    return min(med, key=med.get), med


def sample(runs, bodies, per, seed):
    rng = np.random.default_rng(seed)
    pool, films = {}, {}
    for run in runs:
        T, S = telem(run), Store(run)
        o, med = offset(T, S, bodies, rng)
        print(run, "offset", o, {k: round(v, 1) for k, v in med.items()}, flush=True)
        for b in bodies:
            film = films[(str(run), b)] = Film(run, b)
            L, P, C, F = T["level"][:, b], T["pos"][:, b], T["cam"][:, b], T["focus"][:, b]
            d = np.hypot(P[:, 0] - STAKE[0], P[:, 2] - STAKE[2])
            ok = np.flatnonzero((L == 9) & (np.abs(P).sum(-1) > 0) & (d <= BINS[-1]))
            ok = ok[(ok > 10) & (ok < len(L) - 10)]
            last = -10 ** 9
            for t in ok:
                if t - last < 20 or film.where(int(t)) is None or S.get(b, int(t)) is None:
                    continue
                q = project(C[t + o].astype(np.float64), F[t + o].astype(np.float64), STAKE)
                inview = q is not None and 0 <= q[0] < W and 0 <= q[1] < H
                key = (int(np.searchsorted(BINS, d[t]) - 1), bool(inview))
                pool.setdefault(key, []).append((str(run), b, int(t), q.tolist() if inview else None, float(d[t])))
                last = t
    out = []
    for key in sorted(pool):
        cand = pool[key]
        out += [cand[j] + (key,) for j in rng.permutation(len(cand))[:per]]
        print("stratum", key, "pool", len(cand), "kept", min(per, len(cand)), flush=True)
    return out, films


def student(rows, phrases, wrong, dev):
    from couch.agent.words import Words
    net, words = load("/home/yezus/agent/runs/hands/student/student.pt", dev), Words(str(dev))
    vec = {p: words.embed([p])[0].float() for p in phrases + [wrong]}
    stores, res = {}, []
    for j, (run, b, t, q, d, key) in enumerate(rows):
        if run not in stores:
            stores[run] = Store(run)
        s = stores[run]
        tok, foot = s.get(b, t)
        tok3, foot3 = torch.as_tensor(tok)[None].to(dev).repeat(2, 1, 1, 1, 1), torch.as_tensor(foot)[None].to(dev).repeat(2, 1, 1)
        xy, _, _, conf, vis, side = step(net, tok3, foot3, torch.stack([vec[phrases[j % len(phrases)]], vec[wrong]]).to(dev))
        res.append({"xy": xy.cpu().numpy().tolist(), "conf": conf.cpu().numpy().tolist(), "vis": vis.cpu().numpy().tolist(), "feet": foot[-1, :2].tolist()})
    return res


def grounder(rows, idx, phrases, wrong, log, frames, workers=16):
    local = Local(log=log, workers=workers, timeout=60.0, temperature=0.0, max_tokens=300, instructions="Answer only with the requested JSON.")
    futs = {}
    for j, use in idx:
        ph = wrong if use == "wrong" else phrases[j % len(phrases)]
        futs[(j, use)] = local.ask(GROUND.format(intent=ph), [frames[j]], schema=FIND, key=json.dumps({"gate": j, "use": use}), scale=2)
    out = {}
    for k, f in futs.items():
        try:
            a = f.result()
        except Exception:
            a = None
        if isinstance(a, dict) and isinstance(a.get("point_2d"), list) and len(a["point_2d"]) == 2:
            out[k] = {"visible": bool(a.get("visible")), "side": a.get("side", "none"), "xy": [a["point_2d"][0] * W / 1000, a["point_2d"][1] * H / 1000]}
        else:
            out[k] = None
    local.close()
    return out


def auc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if not len(pos) or not len(neg):
        return None
    return float((np.mean(pos[:, None] > neg[None]) + 0.5 * np.mean(pos[:, None] == neg[None])))


def goal_of_student(r, k):
    xy, feet = np.array(r["xy"][k]), np.array(r["feet"])
    return xy if r["conf"][k] >= 0.3 and np.hypot(*(xy - feet)) >= 15 else None


def score(goals, rows, sel):
    inv = [j for j in sel if rows[j][3] is not None]
    out = [j for j in sel if rows[j][3] is None]
    hit = [goals[j] is not None and float(np.hypot(*(np.array(goals[j]) - rows[j][3]))) <= 25 for j in inv]
    err = [float(np.hypot(*(np.array(goals[j]) - rows[j][3]))) for j in inv if goals[j] is not None]
    noise = [goals[j] is not None for j in out]
    return {"n_in": len(inv), "n_out": len(out), "hit25": round(float(np.mean(hit)), 3) if hit else None, "px_med_in": round(float(np.median(err)), 1) if err else None,
            "goal_rate_in": round(float(np.mean([goals[j] is not None for j in inv])), 3) if inv else None, "noise_rate_out": round(float(np.mean(noise)), 3) if noise else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/home/yezus/agent/runs/s3/x3C,/home/yezus/agent/runs/s3/x3D")
    ap.add_argument("--chain", default="/home/yezus/agent/runs/s3/chain/chain.json")
    ap.add_argument("--per", type=int, default=167)
    ap.add_argument("--ground", type=int, default=450)
    ap.add_argument("--wrong", type=int, default=150)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="/home/yezus/agent/runs/s4/pointer")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wps = {w["id"]: w for w in json.loads(Path(a.chain).read_text())["waypoints"]}
    phrases, wrong = [wps["post_center"]["phrase"]] + wps["post_center"]["variants"], wps["bridge_deck"]["phrase"]
    rows, films = sample([Path(r) for r in a.runs.split(",")], list(range(16)), a.per, a.seed)
    (out / "frames.json").write_text(json.dumps(rows))
    st = student(rows, phrases, wrong, torch.device(a.device))
    rng = np.random.default_rng(a.seed + 1)
    keys = sorted({r[5] for r in rows})
    per = a.ground // len(keys)
    gsel = sorted(int(j) for k in keys for j in rng.permutation([j for j, r in enumerate(rows) if r[5] == k])[:per])
    inv = [j for j in gsel if rows[j][3] is not None]
    wsel = sorted(int(j) for j in rng.permutation(inv)[:a.wrong])
    frames = extract([rows[j] for j in gsel], films)
    frames = {j: frames[k] for k, j in enumerate(gsel)}
    gr = grounder(rows, [(j, "right") for j in gsel] + [(j, "wrong") for j in wsel], phrases, wrong, str(out / "ground_raw.jsonl"), frames)
    (out / "answers.json").write_text(json.dumps({"student": st, "ground": {f"{j}:{u}": v for (j, u), v in gr.items()}}))
    label = [r[3] is not None for r in rows]
    sg = {j: goal_of_student(st[j], 0) for j in range(len(rows))}
    sw = {j: goal_of_student(st[j], 1) for j in range(len(rows))}
    gg = {j: (gr[(j, "right")]["xy"] if gr.get((j, "right")) and gr[(j, "right")]["visible"] else None) for j in gsel}
    gw = {j: (gr[(j, "wrong")]["xy"] if gr.get((j, "wrong")) and gr[(j, "wrong")]["visible"] else None) for j in wsel}
    hy = {j: sg[j] if st[j]["vis"][0] >= 0.5 else gg[j] for j in gsel}
    side = [j for j in gsel if st[j]["vis"][0] < 0.5 and gr.get((j, "right")) and not gr[(j, "right")]["visible"] and gr[(j, "right")]["side"] != "none"]
    va = auc([s["vis"][0] for s in st], label)
    rep = {"n_frames": len(rows), "strata": {f"{k[0]}:{'in' if k[1] else 'out'}": sum(1 for r in rows if r[5] == k) for k in keys}, "bins": BINS,
           "ground_calls": len(gr), "ground_failed": sum(v is None for v in gr.values()),
           "student_vis_auc": round(va, 3) if va is not None else None,
           "student_vis_auc_wrong_phrase": round(auc([s["vis"][1] for s in st], label), 3),
           "student_all": score(sg, rows, range(len(rows))),
           "student_all_wrong_phrase": score(sw, rows, range(len(rows))),
           "student_on_ground_subset": score(sg, rows, gsel),
           "grounder": score(gg, rows, gsel),
           "hybrid": score(hy, rows, gsel) | {"student_share": round(float(np.mean([st[j]["vis"][0] >= 0.5 for j in gsel])), 3), "side_answers": len(side)},
           "student_wrong_on_wrong_subset": score(sw, rows, wsel), "student_right_on_wrong_subset": score(sg, rows, wsel),
           "grounder_wrong_phrase": score(gw, rows, wsel), "grounder_right_on_wrong_subset": score(gg, rows, wsel),
           "by_stratum": {f"{k[0]}:{'in' if k[1] else 'out'}": {"student": score(sg, rows, [j for j in gsel if rows[j][5] == k]), "grounder": score(gg, rows, [j for j in gsel if rows[j][5] == k]),
                                                                  "hybrid": score(hy, rows, [j for j in gsel if rows[j][5] == k])} for k in keys}}
    s, h = rep["student_on_ground_subset"], rep["hybrid"]
    ctl = {"student": (rep["student_wrong_on_wrong_subset"]["hit25"] or 0) <= 0.5 * (rep["student_right_on_wrong_subset"]["hit25"] or 0),
           "grounder": (rep["grounder_wrong_phrase"]["hit25"] or 0) <= 0.5 * (rep["grounder_right_on_wrong_subset"]["hit25"] or 0)}
    rule = {"vis_auc>=0.70": va is not None and va >= 0.70, "hybrid_hit25>=student": (h["hit25"] or 0) >= (s["hit25"] or 0),
            "hybrid_noise<=0.5x_student": (h["noise_rate_out"] or 0) <= 0.5 * (s["noise_rate_out"] or 0)}
    rep |= {"control_wrong_phrase_halves_hit": ctl, "rule": rule, "decision": "hybrid" if all(rule.values()) else "student"}
    (out / "gate.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
