import argparse
import glob
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.perception.encoder import Eyes
from couch.perception.entities import Entities, Owl, queries, roster

STAKE, LAWN, TOP, RAD, COURSE = np.array([260.0, 768.0, 1920.0]), 768.0, 960.0, 70.0, 9
W, H = 320, 240
NAME = ("You play a video game; these are screenshots of your own play. List the things on screen that matter for playing it: the character you "
        "control (kind avatar), enemies (enemy), objects you could stand on, climb, push or use (object), and pickups (pickup). For each give three short "
        "phrases that an open-vocabulary object detector can find, at most 5 words each: first the thing's well-known name if it has one, then two plain "
        "descriptions (colour + shape + everyday noun). Only things with a clear outline: no ground, sky, walls or the score and status overlay. At most 7 entries, exactly one avatar. "
        "Include every object or enemy that your own plan's waypoints name. Your plan's waypoints: {plan}")
SCHEMA = {"type": "object", "properties": {"entities": {"type": "array", "items": {"type": "object", "properties": {"phrases": {"type": "array", "items": {"type": "string"}}, "kind": {"type": "string", "enum": ["avatar", "enemy", "object", "pickup"]}},
          "required": ["phrases", "kind"], "additionalProperties": False}}}, "required": ["entities"], "additionalProperties": False}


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


def stake_box(cam, foc):
    a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    pts = [project(cam, foc, STAKE + [RAD * np.cos(t), y - STAKE[1], RAD * np.sin(t)]) for t in a for y in (LAWN, TOP)]
    if any(p is None for p in pts):
        return None
    p = np.array(pts)
    return np.r_[p.min(0), p.max(0)]


def telem(run):
    parts = sorted(glob.glob(f"{run}/telem/t*.npz"))
    return {k: np.concatenate([np.load(p)[k] for p in parts]) for k in ("level", "pos", "cam", "focus")}


def films(run, b):
    out = []
    for f in sorted(glob.glob(f"{run}/episodes/e{b:02d}_*.npz")):
        ft = np.load(f)["film_tick"]
        if len(ft) > 1:
            out.append((f, ft))
    return out


def decode(f, ks):
    z = np.load(f)
    off, jp = z["film_off"], z["film_jpg"]
    return np.stack([cv2.cvtColor(cv2.imdecode(jp[off[k]:off[k + 1]], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for k in ks])


def foot(run, n):
    root = Path(run) / "store"
    tick = np.memmap(root / "tick.bin", np.int64, "r").reshape(-1, n)
    ft = np.memmap(root / "foot.bin", np.float16, "r").reshape(-1, n, 5)[:len(tick)]
    return tick, ft


def segments(run, bodies, per, L, rng, T, near=1500.0):
    out = []
    for b in bodies:
        cand = []
        for f, ft in films(run, b):
            for s in range(0, len(ft) - L, L):
                t = ft[s:s + L]
                if t[-1] - t[0] != L - 1 or t[-1] >= len(T["level"]):
                    continue
                lv, p = T["level"][t, b], T["pos"][t, b]
                d = np.hypot(p[:, 0] - STAKE[0], p[:, 2] - STAKE[2])
                if (lv == COURSE).mean() > 0.9 and np.median(d) < near:
                    cand.append((f, s, b, int(t[0])))
        out += [cand[j] for j in rng.permutation(len(cand))[:per]]
    return out


def name(args):
    from couch.agent.s2 import S2
    from couch.agent.verify import LUNA_BASE
    rng = np.random.default_rng(args.seed)
    T = telem(args.run)
    segs = segments(args.run, [int(x) for x in args.bodies.split(",")], 1, args.len, rng, T)[:6]
    pics = [decode(f, [s + args.len // 2])[0] for f, s, b, t in segs]
    s2 = S2(model="gpt-6-luna", effort="low", instructions="Answer only with the requested JSON.", base=LUNA_BASE, workers=1, limit=1, timeout=90.0, max_weekly=99, log=str(Path(args.out) / "luna_name.jsonl"))
    try:
        plan = " | ".join(w["phrase"] for w in json.load(open(Path(args.run) / "chain.json"))["waypoints"]) if args.plan else "(none)"
        ans = s2.ask(NAME.format(plan=plan), pics, schema=SCHEMA, key="roster", timeout=90.0).result()
    finally:
        s2.close()
    ents = ans if isinstance(ans, dict) else json.loads(ans)
    ents = ents.get("answer", ents)["entities"]
    ents = [{"phrase": e["phrases"][0], "kind": e["kind"], "alts": e["phrases"][1:3]} for e in ents if e["phrases"]]
    av = [e for e in ents if e["kind"] == "avatar"][:1]
    out = [{"id": 1} | av[0]] + [{"id": 2 + j} | e for j, e in enumerate(e for e in ents if e["kind"] != "avatar")]
    json.dump({"entities": out, "source": "gpt-6-luna on 6 own frames" + (" + the thinker's chain waypoints" if args.plan else ""), "frames": [[b, t + args.len // 2] for f, s, b, t in segs]}, open(Path(args.out) / "roster.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


def run(args):
    dev = torch.device(args.dev)
    rng = np.random.default_rng(args.seed)
    T = telem(args.run)
    ros = roster(json.load(open(args.roster)))
    segs = segments(args.run, [int(x) for x in args.bodies.split(",")], args.per, args.len, rng, T)[:args.n]
    n = len(segs)
    print("segments", n, [(b, t) for f, s, b, t in segs], flush=True)
    frames = np.stack([decode(f, range(s, s + args.len)) for f, s, b, t in segs], 1)
    eyes = Eyes(dev, (H, W), batch_size=n)
    det = Owl(queries(ros), args.det_dev, args.size)
    ent = Entities(ros, n, dev, det=det, hz=args.hz, thr=args.thr, tau=args.tau, sync=True)
    tracks, secs = np.zeros((args.len, n, 8, 11), np.float32), []
    for k in range(args.len):
        patches, _ = eyes(frames[k])
        torch.cuda.synchronize(dev)
        t0 = time.time()
        tracks[k] = ent.step(frames[k], patches)
        torch.cuda.synchronize(dev)
        secs.append(time.time() - t0)
    np.savez_compressed(Path(args.out) / f"tracks_{args.tag}.npz", tracks=tracks, segs=np.array([(b, t) for f, s, b, t in segs]), secs=np.array(secs))
    res = score(args, T, segs, tracks, ros) | {"step_ms_sync": {"mean": 1e3 * float(np.mean(secs)), "p90": 1e3 * float(np.percentile(secs, 90))}, "n_bodies": n, "ticks": args.len, "roster": ros,
                                               "detector": {"size": args.size, "hz": args.hz, "thr": args.thr, "tau": args.tau, "frames": ent.stats["det_frames"], "hud_passes_by_id": {k: v for k, v in ent.stats.items() if k.startswith("hud_")}}}
    if args.speed:
        res |= speed(args, ros, frames, eyes, det)
    json.dump(res, open(Path(args.out) / f"gate_{args.tag}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    if args.look:
        look(args, T, segs, frames, tracks, ros)


def speed(args, ros, frames, eyes, det):
    dev = torch.device(args.dev)
    out = {}
    for B in (10, 40):
        x = frames[0, :1].repeat(B, 0)
        det(x)
        torch.cuda.synchronize(args.det_dev)
        t0 = time.time()
        for _ in range(10):
            det(x)
        torch.cuda.synchronize(args.det_dev)
        out[f"det_fps_b{B}"] = 10 * B / (time.time() - t0)
    n = 40
    fr = np.concatenate([frames[:, j % frames.shape[1]][:, None] for j in range(n)], 1)
    eyes40 = Eyes(dev, (H, W), batch_size=n)
    ent = Entities(ros, n, dev, det=det, hz=args.hz, thr=args.thr, tau=args.tau, sync=False)
    secs, lags = [], []
    for k in range(min(300, len(fr))):
        patches, _ = eyes40(fr[k])
        torch.cuda.synchronize(dev)
        t0 = time.time()
        e = ent.step(fr[k], patches)
        torch.cuda.synchronize(dev)
        secs.append(time.time() - t0)
        lags.append(ent.stats["det_lag"])
        time.sleep(max(0.0, 0.09 - secs[-1]))
    out["async_40"] = {"step_ms_mean": 1e3 * float(np.mean(secs)), "step_ms_p99": 1e3 * float(np.percentile(secs, 99)), "det_lag_ticks_median": float(np.median(lags)), "det_frames_per_s": ent.stats["det_frames"] / (len(secs) * 0.09),
                       "tracks_per_body": float((e[:, :, 10] > 0).sum(1).mean()), "tick_s": 0.09}
    return out


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def boot(fn, groups, rng, B=500):
    u = np.unique(groups)
    v = [fn(np.isin(groups, rng.choice(u, len(u)))) for _ in range(B)]
    v = [x for x in v if x is not None]
    return [float(np.percentile(v, 5)), float(np.percentile(v, 95))] if v else None


def score(args, T, segs, tracks, ros):
    rng = np.random.default_rng(1)
    L, n = tracks.shape[:2]
    S = len(T["level"][0])
    tick, ft = foot(args.run, S)
    row = {int(t): r for r, t in enumerate(tick[:, 0])}
    A, K, F = [], [], []
    for j, (f, s, b, t0) in enumerate(segs):
        for k in range(L):
            t = t0 + k
            if T["level"][t, b] != COURSE:
                continue
            cam, foc, pos = T["cam"][t, b].astype(np.float64), T["focus"][t, b].astype(np.float64), T["pos"][t, b].astype(np.float64)
            e = tracks[k, j]
            q = project(cam, foc, pos)
            r = row.get(t)
            fh = ft[r, b].astype(np.float32) if r is not None else None
            av = e[0] if e[0, 0] == 1 else None
            ina = q is not None and 0 <= q[0] < W and 0 <= q[1] < H
            qm = project(cam, foc, pos + [0, 80, 0]) if ina else None
            qt = project(cam, foc, pos + [0, 160, 0]) if ina else None
            on = av is not None and qm is not None and qt is not None and any(abs(z[0] - av[2]) <= av[4] / 2 + 4 and abs(z[1] - av[3]) <= av[5] / 2 + 4 for z in (q, qm, qt))
            A.append((j, ina, q if ina else (np.nan, np.nan), av is not None and av[10] > 0, (av[2], av[3] + av[5] / 2) if av is not None else (np.nan, np.nan), (av[2], av[3]) if av is not None else (np.nan, np.nan),
                      fh[:2] if fh is not None and fh[2] > 0.5 else (np.nan, np.nan), av[5] if av is not None else np.nan, qm if qm is not None else (np.nan, np.nan), on))
            box = stake_box(cam, foc)
            ins = box is not None and box[2] > 0 and box[0] < W and box[3] > 0 and box[1] < H and np.linalg.norm(STAKE - cam) < 4000
            sk = e[(e[:, 0] == args.stake) & (e[:, 10] > 0)]
            K.append((j, ins, box if ins else np.full(4, np.nan), sk[:, 2:4].copy()))
            fo = e[(e[:, 0] == args.foe) & (e[:, 10] > 0)]
            F.append((j, av is not None and av[10] > 0 and len(fo) > 0, float(np.linalg.norm((pos - STAKE)[[0, 2]])), (av[2:4] if av is not None else np.full(2, np.nan)), fo[0, 2:4] if len(fo) else np.full(2, np.nan),
                      sk[0, 2:4] if len(sk) else np.full(2, np.nan), av[5] if av is not None else np.nan))
    res = {}
    g = np.array([a[0] for a in A])
    ina, vis = np.array([a[1] for a in A]), np.array([a[3] for a in A])
    q, bot, cen, fh, ah, qm = (np.array([a[i] for a in A], np.float64) for i in (2, 4, 5, 6, 7, 8))
    onm = np.array([a[9] for a in A])
    eb, ef = np.linalg.norm(bot - q, axis=1), np.linalg.norm(fh - q, axis=1)
    m = ina & vis
    prior = np.nanmedian(q[ina], 0)
    sh = np.roll(bot, L, 0)
    res["avatar"] = {"rows_in_view": int(ina.sum()), "recall": float(vis[ina].mean()), "recall_ci90": boot(lambda s: float(vis[ina & s].mean()), g, rng),
                     "track_bottom_vs_telemetry_px": {"median": float(np.median(eb[m])), "p90": float(np.percentile(eb[m], 90)), "n": int(m.sum())},
                     "track_bottom_vs_foot_head_px": {"median": float(np.nanmedian(np.linalg.norm(bot - fh, axis=1)[m])), "n": int((m & ~np.isnan(fh[:, 0])).sum())},
                     "control_foot_head_vs_telemetry_px": {"median": float(np.nanmedian(ef[m])), "n": int((m & ~np.isnan(fh[:, 0])).sum())},
                     "control_constant_prior_px": {"median": float(np.median(np.linalg.norm(prior - q[m], axis=1)))},
                     "control_other_segment_track_px": {"median": float(np.nanmedian(np.linalg.norm(sh - q, axis=1)[m]))},
                     "within_16px": float((eb[m] < 16).mean()), "track_box_h_median": float(np.nanmedian(ah[m])),
                     "box_on_avatar": float(onm[m].mean()), "box_on_avatar_ci90": boot(lambda s: float(onm[m & s].mean()), g, rng),
                     "track_centre_vs_telemetry_mid_px": {"median": float(np.nanmedian(np.linalg.norm(cen - qm, axis=1)[m])), "p90": float(np.nanpercentile(np.linalg.norm(cen - qm, axis=1)[m], 90))},
                     "control_constant_prior_mid_px": {"median": float(np.nanmedian(np.linalg.norm(np.nanmedian(qm[ina], 0) - qm[m], axis=1)))}}
    g = np.array([k[0] for k in K])
    ins = np.array([k[1] for k in K])
    box = np.array([k[2] for k in K])

    def inside(c, bx, pad):
        return (c[:, 0] >= bx[0] - pad) & (c[:, 0] <= bx[2] + pad) & (c[:, 1] >= bx[1] - pad) & (c[:, 1] <= bx[3] + pad)
    hit, err, prec = np.zeros(len(K), bool), np.full(len(K), np.nan), []
    sbox = box[np.roll(np.arange(len(K)), len(K) // 2)]
    chance = np.zeros(len(K), bool)
    for i, (j, iv, bx, cs) in enumerate(K):
        if not len(cs):
            continue
        pad = max(8.0, 0.25 * max(bx[2] - bx[0], bx[3] - bx[1])) if iv else 0
        if iv:
            c = np.array([(bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2])
            hit[i] = inside(cs, bx, pad).any()
            err[i] = np.linalg.norm(cs - c, axis=1).min()
            prec += list(inside(cs, bx, pad))
        else:
            prec += [False] * len(cs)
        if ins[i] and not np.isnan(sbox[i, 0]):
            chance[i] = inside(cs, sbox[i], max(8.0, 0.25 * max(sbox[i, 2] - sbox[i, 0], sbox[i, 3] - sbox[i, 1]))).any()
    res["stake"] = {"rows_in_view": int(ins.sum()), "recall": float(hit[ins].mean()), "recall_ci90": boot(lambda s: float(hit[ins & s].mean()), g, rng),
                    "control_recall_time_shuffled_box": float(chance[ins].mean()), "centre_err_px": {"median": float(np.nanmedian(err[ins])), "n": int((~np.isnan(err[ins])).sum())},
                    "precision": float(np.mean(prec)) if prec else None, "n_tracks": len(prec), "box_h_median": float(np.nanmedian((box[:, 3] - box[:, 1])[ins]))}
    g = np.array([x[0] for x in F])
    ok = np.array([x[1] for x in F])
    d3 = np.array([x[2] for x in F])
    av, fo, sk, ah = (np.array([x[i] for x in F], np.float64) for i in (3, 4, 5, 6))
    ds = np.linalg.norm(fo - av, axis=1)
    dn = ds / np.maximum(ah, 8)
    fsh = np.roll(fo, L, 0)
    okc = ok & ~np.isnan(fsh[:, 0])
    dsk = np.linalg.norm(sk - av, axis=1)
    oks = ~np.isnan(dsk) & ~np.isnan(av[:, 0])
    res["foe"] = {"rows_both_visible": int(ok.sum()), "rows_course": len(F), "spearman_screen_vs_3d": spearman(ds[ok], d3[ok]), "ci90": boot(lambda s: spearman(ds[ok & s], d3[ok & s]), g, rng),
                  "spearman_scaled_by_avatar_h": spearman(dn[ok], d3[ok]), "control_other_segment_foe": spearman(np.linalg.norm(fsh - av, axis=1)[okc], d3[okc]),
                  "anchor_stake_track_vs_3d": spearman(dsk[oks], d3[oks]), "anchor_n": int(oks.sum())}
    v = tracks[..., 10] > 0
    res["tracks_per_frame"] = {"mean": float(v.sum(-1).mean()), "any": float(v.any(-1).mean()), "by_id": {str(e["id"]): float(((tracks[..., 0] == e["id"]) & v).any(-1).mean()) for e in ros}}
    return res


def look(args, T, segs, frames, tracks, ros):
    col = {1: (0, 255, 255), args.stake: (0, 165, 255), args.foe: (0, 0, 255)}
    tiles = []
    for j in range(min(8, len(segs))):
        for k in np.linspace(5, args.len - 1, 6).astype(int):
            f, s, b, t0 = segs[j]
            t = t0 + k
            im = cv2.cvtColor(frames[k, j], cv2.COLOR_RGB2BGR).copy()
            cam, foc = T["cam"][t, b].astype(np.float64), T["focus"][t, b].astype(np.float64)
            bx = stake_box(cam, foc)
            if bx is not None:
                cv2.rectangle(im, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (255, 255, 255), 1)
            q = project(cam, foc, T["pos"][t, b].astype(np.float64))
            if q is not None:
                cv2.drawMarker(im, (int(q[0]), int(q[1])), (255, 0, 255), cv2.MARKER_CROSS, 8, 1)
            for e in tracks[k, j]:
                if e[0] > 0:
                    c = col.get(int(e[0]), (0, 255, 0))
                    cv2.rectangle(im, (int(e[2] - e[4] / 2), int(e[3] - e[5] / 2)), (int(e[2] + e[4] / 2), int(e[3] + e[5] / 2)), c, 2 if e[10] else 1)
                    cv2.putText(im, f"{int(e[0])}", (int(e[2] - e[4] / 2), int(e[3] - e[5] / 2) + 9), 0, 0.35, c, 1)
            cv2.putText(im, f"b{b} t{t}", (2, 236), 0, 0.35, (255, 255, 255), 1)
            tiles.append(im)
    rows = [np.concatenate(tiles[i:i + 6], 1) for i in range(0, len(tiles), 6)]
    cv2.imwrite(str(Path(args.out) / f"sheet_{args.tag}.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 80])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("name", "run"))
    ap.add_argument("--run", default="/home/yezus/agent/runs/s4/lantern/probe")
    ap.add_argument("--out", default="/home/yezus/agent/runs/s4/ent/E1")
    ap.add_argument("--roster", default="/home/yezus/agent/runs/s4/ent/E1/roster.json")
    ap.add_argument("--bodies", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--per", type=int, default=5)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--len", type=int, default=300)
    ap.add_argument("--stake", type=int, default=3)
    ap.add_argument("--foe", type=int, default=2)
    ap.add_argument("--hz", type=float, default=2.5)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--thr", type=float, default=0.2)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--det-dev", default="cuda:1")
    ap.add_argument("--tag", default="probe")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=int, default=0)
    ap.add_argument("--look", type=int, default=1)
    ap.add_argument("--plan", type=int, default=1)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    name(a) if a.mode == "name" else run(a)
