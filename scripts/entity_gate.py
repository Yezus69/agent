import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from couch.agent.chain import aim
from couch.agent.scorer import ROW
from couch.agent.student import load as load_student, step
from pointer_gate import Film, Store, W, H, extract, offset, project, telem

BASE, TOP = np.array([260.0, 768.0, 1920.0]), np.array([260.0, 973.0, 1920.0])
BINS = (0, 900, 2000)
OWL = "/home/yezus/models/owlv2-base-patch16-ensemble"
ASK = ("You are about to play a 3D video game whose objective is: \"{objective}\". Your plan is this chain of waypoints:\n{wps}\n"
       "Name the things on the screen your bodies should track: the character you control (kind avatar, id 1) and each enemy, object or pickup that "
       "matters for the objective (kinds enemy, object, pickup), each with a unique integer id of 2 or more and a phrase of 1-4 words saying how it looks, "
       "the words an object detector understands (a color and a noun). For each waypoint give entity, the id of one of your entities when the destination "
       "is that thing itself (null when it is a place), and on: top, side or near (null without an entity). Answer JSON only.")


def think(chain, out, frames=()):
    from couch.agent.s2 import Local
    c = json.loads(Path(chain).read_text())
    wps = "\n".join(f"- {w['id']}: {w['phrase']}" for w in c["waypoints"])
    ent = {"type": "object", "properties": {"id": {"type": "integer"}, "phrase": {"type": "string", "maxLength": 40}, "kind": {"type": "string", "enum": ["avatar", "enemy", "object", "pickup"]}}, "required": ["id", "phrase", "kind"], "additionalProperties": False}
    wp = {"type": "object", "properties": {"id": {"type": "string"}, "entity": {"type": ["integer", "null"]}, "on": {"type": ["string", "null"], "enum": ["top", "side", "near", None]}}, "required": ["id", "entity", "on"], "additionalProperties": False}
    schema = {"type": "object", "properties": {"entities": {"type": "array", "items": ent, "minItems": 1, "maxItems": 8}, "waypoints": {"type": "array", "items": wp, "maxItems": 8}}, "required": ["entities", "waypoints"], "additionalProperties": False}
    local = Local(log=str(out / "think_raw.jsonl"), workers=1, timeout=300.0, temperature=0.0, max_tokens=4000, instructions="Answer only with the requested JSON.")
    see = f" Attached are {len(frames)} frames of your own play, frame k seen while a body headed for waypoint k." if frames else ""
    ans = local.ask(ASK.format(objective=c["objective"], wps=wps) + see + " Format: " + json.dumps(schema), list(frames), key="e3-entities").result()
    ans = {"entities": [{"id": e.get("id"), "phrase": e.get("phrase") or e.get("description"), "kind": e.get("kind")} for e in ans["entities"]],
           "waypoints": [{"id": w.get("id") or w.get("name"), "entity": w.get("entity"), "on": w.get("on")} for w in ans["waypoints"]]}
    local.close()
    (out / "entities.json").write_text(json.dumps(ans, indent=1))
    return ans


def segdist(p, a, b):
    ab, ap = b - a, p - a
    t = float(np.clip(ap @ ab / max(ab @ ab, 1e-9), 0, 1))
    return float(np.linalg.norm(p - (a + t * ab)))


def sample(run, n, per, seed, lo_frac):
    rng = np.random.default_rng(seed)
    T, S = telem(run), Store(run, n)
    o, med = offset(T, S, list(range(n)), rng)
    pool = {}
    for b in range(n):
        film = Film(run, b)
        L, P, C, F = T["level"][:, b], T["pos"][:, b], T["cam"][:, b], T["focus"][:, b]
        d = np.hypot(P[:, 0] - BASE[0], P[:, 2] - BASE[2])
        ok = np.flatnonzero((L == 9) & (np.abs(P).sum(-1) > 0) & (d < BINS[-1]))
        ok = ok[(ok > 10) & (ok < len(L) - 10)]
        last = -10 ** 9
        for t in ok:
            if t - last < 15:
                continue
            q0, q1 = (project(C[t + o].astype(np.float64), F[t + o].astype(np.float64), p) for p in (BASE, TOP))
            if q0 is None or q1 is None or not all(0 <= q[0] < W and 0 <= q[1] < H for q in (q0, q1)) or film.where(int(t)) is None or S.get(b, int(t)) is None:
                continue
            pool.setdefault(int(np.searchsorted(BINS, d[t], "right") - 1), []).append((str(run), b, int(t), q0.tolist(), q1.tolist(), float(d[t])))
            last = t
    rows = []
    for k in sorted(pool):
        rows += [pool[k][j] for j in rng.permutation(len(pool[k]))[:per]]
    return rows, {(str(run), b): Film(run, b) for b in range(n)}, S, o, med, {k: len(v) for k, v in pool.items()}


@torch.no_grad()
def detect(frames, phrases, dev, bs=32):
    from transformers import AutoTokenizer, Owlv2ForObjectDetection
    tok, net = AutoTokenizer.from_pretrained(OWL), Owlv2ForObjectDetection.from_pretrained(OWL, torch_dtype=torch.float16).to(dev).eval()
    t = tok(phrases, padding="max_length", max_length=16, return_tensors="pt").to(dev)
    mean, std = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev)[:, None, None], torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev)[:, None, None]
    out, t0 = [], time.time()
    for s in range(0, len(frames), bs):
        im = torch.as_tensor(np.stack(frames[s:s + bs]), device=dev).permute(0, 3, 1, 2).float() / 255
        sq = torch.full((len(im), 3, max(W, H), max(W, H)), 0.5, device=dev)
        sq[:, :, :H, :W] = im
        px = ((torch.nn.functional.interpolate(sq, size=(960, 960), mode="bilinear", align_corners=False) - mean) / std).half()
        x = {"pixel_values": px, "input_ids": t["input_ids"].repeat(len(im), 1), "attention_mask": t["attention_mask"].repeat(len(im), 1)}
        r = net(**x)
        logits, boxes = r.logits.float().sigmoid().cpu().numpy(), r.pred_boxes.float().cpu().numpy()
        for lg, bx in zip(logits, boxes):
            k = lg.argmax(0)
            out.append([(float(lg[k[q], q]), bx[k[q]] * max(W, H)) for q in range(len(phrases))])
    torch.cuda.synchronize(dev)
    return out, (time.time() - t0) / max(1, len(frames))


def student_goals(rows, S, phrases, dev):
    from couch.agent.words import Words
    net, words = load_student("/home/yezus/agent/runs/hands/student/student.pt", dev), Words(str(dev))
    vec = {p: words.embed([p])[0].float() for p in phrases}
    out = []
    for j, (run, b, t, *_) in enumerate(rows):
        tok, foot = S.get(b, t)
        ph = phrases[j % len(phrases)]
        xy, _, _, conf, vis, _ = step(net, torch.as_tensor(tok)[None].to(dev), torch.as_tensor(foot)[None].to(dev), vec[ph][None].to(dev))
        xy, conf = xy[0].cpu().numpy(), float(conf[0])
        out.append(xy if conf >= 0.3 and np.hypot(*(xy - foot[-1, :2])) >= 15 else None)
    return out


def live_goals(run, rows, n):
    plan = np.fromfile(Path(run) / "plan.bin", ROW)
    plan = plan[:len(plan) // n * n].reshape(-1, n)
    at = {int(r["tick"][0]): r for r in plan}
    out = []
    for run_, b, t, *_ in rows:
        r = at.get(t)
        out.append(np.array([float(r["gx"][b]), float(r["gy"][b])]) if r is not None and r["i"][b] >= 0 else None)
    return out


def boot(rows, x, y, reps=2000, seed=0):
    bodies = np.array([r[1] for r in rows])
    ub, rng = np.unique(bodies), np.random.default_rng(seed)
    idx = {u: np.flatnonzero(bodies == u) for u in ub}
    d = []
    for _ in range(reps):
        s = np.concatenate([idx[u] for u in rng.choice(ub, len(ub))])
        d.append(np.mean(x[s]) - np.mean(y[s]))
    return [round(float(np.percentile(d, 5)), 3), round(float(np.percentile(d, 95)), 3)]


def score(goals, rows, target):
    seg = np.array([segdist(np.asarray(g, float), np.array(r[3]), np.array(r[4])) if g is not None else np.inf for g, r in zip(goals, rows)])
    pt = np.array([float(np.hypot(*(np.asarray(g, float) - np.array(r[3] if target == "side" else r[4])))) if g is not None else np.inf for g, r in zip(goals, rows)])
    has = np.isfinite(seg)
    return {"n": len(rows), "goal_rate": round(float(has.mean()), 3), "seg_px_med": round(float(np.median(seg[has])), 1) if has.any() else None,
            "pt_px_med": round(float(np.median(pt[has])), 1) if has.any() else None, "hit25_seg": round(float((seg <= 25).mean()), 3), "hit25_pt": round(float((pt <= 25).mean()), 3)}, (seg <= 25).astype(float)


JUDGE = ("This is one frame of a 3D video game, enlarged. A red ring is drawn on it. The player is heading for this: \"{phrase}\" (the thing: {thing}). "
         "Ignore where the character stands now. Is the centre of the red ring on that thing itself, at the spot the description names? yes only when it clearly is; "
         "no when it is on something else (ground, fence, sky, another object) or you cannot tell.")


def windows(run, ids):
    out, cur = {w: [] for w in ids}, {}
    for line in open(Path(run) / "chain.jsonl"):
        r = json.loads(line)
        b, t, k = r["env"], r["tick"], r["kind"]
        if b < 0:
            continue
        if k in ("draw", "leave", "enter", "advance", "timeout", "timeout_advance", "reset") and b in cur:
            w, t0 = cur.pop(b)
            if w in out:
                out[w].append((b, t0, t))
        if k == "draw":
            cur[b] = (r["wp"], t)
    return out


def judge(a, out, dev):
    import cv2
    from couch.agent.s2 import Local
    from couch.agent.player import CHECKS
    run = Path(a.judge_run)
    c = json.loads((run / "chain.json").read_text())
    T, S, rng = telem(run), Store(run, a.judge_n), np.random.default_rng(a.seed + 9)
    win, films, rows = windows(run, [w["id"] for w in c["waypoints"]]), {}, []
    look = []
    for w in c["waypoints"]:
        ok = [(b, (t0 + t1) // 2) for b, t0, t1 in win[w["id"]] if t1 - t0 > 40 and Film(run, b).where((t0 + t1) // 2) is not None]
        look.append(ok[int(rng.integers(len(ok)))] if ok else None)
    have = [(k, x) for k, x in enumerate(look) if x is not None]
    shots = extract([(str(run), b, t) for _, (b, t) in have], {(str(run), b): Film(run, b) for _, (b, t) in have})
    ans = json.loads(Path(a.judge_entities).read_text()) if a.judge_entities else think(run / "chain.json", out / "judge", [shots[j] for j in range(len(have))] if len(have) == len(look) else ())
    print("judge thinker", json.dumps(ans), flush=True)
    ents, wmap = {e["id"]: e for e in ans["entities"]}, {w["id"]: w for w in ans["waypoints"]}
    named = [w for w in c["waypoints"] if ents.get(wmap.get(w["id"], {}).get("entity"), {}).get("kind") not in (None, "avatar")]
    for w in named:
        cand = []
        for b, t0, t1 in win[w["id"]]:
            film = films.setdefault((str(run), b), Film(run, b))
            for t in range(t0 + 10, t1, 30):
                if t < len(T["level"]) - 10 and T["level"][t, b] == 9 and film.where(t) is not None and S.get(b, t) is not None:
                    cand.append((str(run), b, t, w["id"]))
        rows += [cand[j] for j in rng.permutation(len(cand))[:a.judge_k]]
        print("judge", w["id"], "windows", len(win[w["id"]]), "frames", len(cand), flush=True)
    frames = extract([r[:3] for r in rows], films)
    frames = [frames[j] for j in range(len(rows))]
    phr = list(dict.fromkeys(ents[wmap[r[3]]["entity"]]["phrase"] for r in rows))
    det, spf = detect(frames, phr, dev)
    wps = {w["id"]: w for w in c["waypoints"]}
    eg, sg = [], []
    net_rows = {}
    for wid in dict.fromkeys(r[3] for r in rows):
        idx = [j for j, r in enumerate(rows) if r[3] == wid]
        arms = [wps[wid]["phrase"]] + wps[wid].get("variants", [])
        for j, g in zip(idx, student_goals([rows[j] for j in idx], S, arms, dev)):
            net_rows[j] = g
    for j, r in enumerate(rows):
        e, on = ents[wmap[r[3]]["entity"]], wmap[r[3]].get("on") or "near"
        sc, bx = det[j][phr.index(e["phrase"])]
        eg.append(np.array(aim(bx, on)) if sc >= a.thr else None)
        sg.append(net_rows[j])
    sh = []
    for j, r in enumerate(rows):
        same = [k for k, q in enumerate(rows) if q[3] == r[3] and k != j and eg[k] is not None]
        sh.append(eg[same[int(rng.integers(len(same)))]] if same and eg[j] is not None else None)
    e3 = [eg[j] if eg[j] is not None else sg[j] for j in range(len(rows))]
    local = Local(log=str(out / "judge_raw.jsonl"), workers=16, timeout=120.0, temperature=0.0, max_tokens=100, instructions="Answer only with the requested JSON.")
    futs = {}
    for j, r in enumerate(rows):
        thing = ents[wmap[r[3]]["entity"]]["phrase"]
        for name, g in (("entity", eg[j]), ("student", sg[j]), ("shuffled", sh[j])):
            if g is None:
                continue
            im = cv2.resize(frames[j], (W * 2, H * 2), interpolation=cv2.INTER_NEAREST)
            cv2.circle(im, (int(g[0] * 2), int(g[1] * 2)), 9, (255, 0, 0), 2)
            futs[(j, name)] = local.ask(JUDGE.format(phrase=wps[r[3]]["phrase"], thing=thing), [im], schema=CHECKS, key=json.dumps({"j": j, "use": name}), scale=1)
    yes = {k: bool((f.result() or {}).get("yes")) for k, f in futs.items()}
    local.close()
    rep = {"run": str(run), "thinker": ans, "thr": a.thr, "owl_s_per_frame": round(spf, 4), "per_waypoint": {}}
    for wid in dict.fromkeys(r[3] for r in rows):
        idx = [j for j, r in enumerate(rows) if r[3] == wid]
        e = ents[wmap[wid]["entity"]]
        m = lambda name: [yes.get((j, name), False) for j in idx]
        det_ = [eg[j] is not None for j in idx]
        e3y = [yes.get((j, "entity"), False) if eg[j] is not None else yes.get((j, "student"), False) for j in idx]
        x, y = np.array(e3y, float), np.array(m("student"), float)
        rep["per_waypoint"][wid] = {"entity": e, "on": wmap[wid].get("on"), "n": len(idx), "bodies": len({rows[j][1] for j in idx}), "det_rate": round(float(np.mean(det_)), 3),
                                    "on_target_entity_given_det": round(float(np.mean([yes[(j, "entity")] for j in idx if eg[j] is not None])), 3) if any(det_) else None,
                                    "on_target_student_given_det": round(float(np.mean([yes.get((j, "student"), False) for j in idx if eg[j] is not None])), 3) if any(det_) else None,
                                    "on_target_shuffled_given_det": round(float(np.mean([yes.get((j, "shuffled"), False) for j in idx if sh[j] is not None])), 3) if any(s is not None for s in [sh[j] for j in idx]) else None,
                                    "on_target_e3": round(float(x.mean()), 3), "on_target_student": round(float(y.mean()), 3),
                                    "e3_minus_student_ci90_body": boot([rows[j] for j in idx], x, y)}
        print("judge", wid, json.dumps(rep["per_waypoint"][wid]), flush=True)
    (out / "judge.json").write_text(json.dumps(rep, indent=1))
    (out / "judge_rows.json").write_text(json.dumps({"rows": rows, "entity": [None if g is None else g.tolist() for g in eg], "student": [None if g is None else np.asarray(g).tolist() for g in sg], "yes": [[list(k), v] for k, v in yes.items()]}))


def calib(a, out):
    import cv2
    from couch.agent.s2 import Local
    from couch.agent.player import CHECKS
    run = Path(a.run)
    rows = json.loads((out / "rows.json").read_text())["rows"]
    rng = np.random.default_rng(a.seed + 3)
    rows = [rows[j] for j in rng.permutation(len(rows))[:a.calib]]
    films = {(r[0], r[1]): Film(run, r[1]) for r in rows}
    frames = extract([r[:3] for r in rows], films)
    phrase = json.loads((run / "chain.json").read_text())["waypoints"][0]["phrase"]
    local = Local(log=str(out / "calib_raw.jsonl"), workers=16, timeout=120.0, temperature=0.0, max_tokens=100, instructions="Answer only with the requested JSON.")
    futs = {}
    for j, r in enumerate(rows):
        mid = (np.array(r[3]) + np.array(r[4])) / 2
        off = mid + np.array([70.0 if mid[0] < W / 2 else -70.0, 0.0])
        for name, g in (("true", mid), ("false", off)):
            im = cv2.resize(frames[j], (W * 2, H * 2), interpolation=cv2.INTER_NEAREST)
            cv2.circle(im, (int(g[0] * 2), int(g[1] * 2)), 9, (255, 0, 0), 2)
            futs[(j, name)] = local.ask(JUDGE.format(phrase=phrase, thing=a.calib_thing), [im], schema=CHECKS, key=json.dumps({"j": j, "use": name}), scale=1)
    yes = {k: bool((f.result() or {}).get("yes")) for k, f in futs.items()}
    local.close()
    rep = {"n": len(rows), "thing": a.calib_thing, "yes_true": round(float(np.mean([yes[(j, "true")] for j in range(len(rows))])), 3), "yes_false": round(float(np.mean([yes[(j, "false")] for j in range(len(rows))])), 3)}
    print("calib", json.dumps(rep), flush=True)
    (out / "calib.json").write_text(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="/home/yezus/agent/runs/s4/lantern/probe")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--per", type=int, default=300)
    ap.add_argument("--thr", type=float, default=0.1)
    ap.add_argument("--entities", default="", help="a thinker's entities.json; empty: ask the local model once")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="/home/yezus/agent/runs/s4/ent/E3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--judge-run", default="")
    ap.add_argument("--judge-n", type=int, default=40)
    ap.add_argument("--judge-k", type=int, default=40)
    ap.add_argument("--judge-entities", default="")
    ap.add_argument("--calib", type=int, default=0)
    ap.add_argument("--calib-thing", default="wooden post")
    a = ap.parse_args()
    out, dev = Path(a.out), torch.device(a.device)
    out.mkdir(parents=True, exist_ok=True)
    if a.calib:
        return calib(a, out)
    if a.judge_run:
        (out / "judge").mkdir(exist_ok=True)
        return judge(a, out, dev)
    run = Path(a.run)
    c = json.loads((run / "chain.json").read_text())
    ans = json.loads(Path(a.entities).read_text()) if a.entities else think(run / "chain.json", out)
    ents = {e["id"]: e for e in ans["entities"]}
    wmap = {w["id"]: w for w in ans["waypoints"]}
    tgt = {wid: (ents.get(wmap.get(wid, {}).get("entity")) or {}, wmap.get(wid, {}).get("on") or "near") for wid in ("stake_jump_base", "post_center")}
    print("thinker entities", json.dumps(ans), flush=True)
    rows, films, S, o, med, pool = sample(run, a.n, a.per, a.seed, 0)
    print("offset", o, "pool", pool, "rows", len(rows), flush=True)
    frames = extract([r[:3] for r in rows], films)
    frames = [frames[j] for j in range(len(rows))]
    phrases = [tgt["stake_jump_base"][0].get("phrase") or "", tgt["post_center"][0].get("phrase") or ""]
    queries = list(dict.fromkeys([p for p in phrases if p]))
    det, spf = detect(frames, queries, dev)
    rng = np.random.default_rng(a.seed + 5)
    perm = rng.permutation(len(rows))
    rep = {"run": str(run), "offset": o, "pool": {str(k): v for k, v in pool.items()}, "bins": BINS, "thinker": ans, "queries": queries, "owl_s_per_frame": round(spf, 4), "thr": a.thr}
    by = np.searchsorted(BINS, [r[5] for r in rows], "right") - 1
    for wid, on in (("stake_jump_base", tgt["stake_jump_base"][1]), ("post_center", tgt["post_center"][1])):
        e = tgt[wid][0]
        target = "top" if on == "top" else "side"
        wps = {w["id"]: w for w in c["waypoints"]}
        arms = [wps[wid]["phrase"]] + wps[wid].get("variants", [])
        q = queries.index(e["phrase"]) if e.get("phrase") in queries else None
        boxes = [d[q] if q is not None and d[q][0] >= a.thr else None for d in det]
        eg = [np.array(aim(bx[1], on)) if bx is not None else None for bx in boxes]
        sh = [eg[perm[j]] for j in range(len(rows))]
        inbox = [bx is not None and abs(r[3][0] / 2 + r[4][0] / 2 - bx[1][0]) <= bx[1][2] / 2 and abs(r[3][1] / 2 + r[4][1] / 2 - bx[1][1]) <= bx[1][3] / 2 for bx, r in zip(boxes, rows)]
        sg = student_goals(rows, S, arms, dev)
        lg = live_goals(run, rows, a.n) if wid == "stake_jump_base" else [None] * len(rows)
        res = {"entity": e, "on": on, "target": target, "det_rate": round(float(np.mean([b is not None for b in boxes])), 3), "det_contains_axis_mid": round(float(np.mean(inbox)), 3)}
        for name, g in (("entity", eg), ("student", sg), ("live_student", lg), ("entity_shuffled", sh)):
            res[name], _ = score(g, rows, target)
            res[name]["by_bin"] = {f"{BINS[k]}-{BINS[k + 1] if k + 1 < len(BINS) else 'inf'}": score([g[j] for j in np.flatnonzero(by == k)], [rows[j] for j in np.flatnonzero(by == k)], target)[0] for k in range(len(BINS) - 1)}
        x, y = score(eg, rows, target)[1], score(sg, rows, target)[1]
        res["hit25_seg_entity_minus_student_ci90_body"] = boot(rows, x, y)
        both = [j for j in range(len(rows)) if eg[j] is not None and sg[j] is not None]
        res["paired_seg_px_med_entity_vs_student"] = [round(float(np.median([segdist(eg[j], np.array(rows[j][3]), np.array(rows[j][4])) for j in both])), 1) if both else None,
                                                      round(float(np.median([segdist(sg[j], np.array(rows[j][3]), np.array(rows[j][4])) for j in both])), 1) if both else None, len(both)]
        rep[wid] = res
        print(wid, json.dumps(res), flush=True)
    (out / "gate.json").write_text(json.dumps(rep, indent=1))
    (out / "rows.json").write_text(json.dumps({"rows": rows, "det": [[(s, b.tolist()) for s, b in d] for d in det]}))


if __name__ == "__main__":
    main()
