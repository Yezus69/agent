import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.squirrel import PD, Novelty, Place, Replay, Stores, place_loss
from couch.agent.surgery import place_quality
from ladder import stage
from landings import telemetry

MAIN = Path("/home/yezus/agent")
CLEAN = MAIN / "runs/s5/learner/CLEAN_STORES.json"
ZONES = ("grounds", "door", "castle", "painting room", "BoB", "lawn", "other")


class Holder:
    def __init__(self, place, rho, dev):
        self.place, self.place_rho, self.dev = place, torch.tensor(float(rho), device=dev), torch.device(dev)


def log(run, row):
    print(json.dumps(row), flush=True)
    with open(run / "audit.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")


def pretrain(a, run, dev):
    stores = Stores([str(MAIN / s["store"]) for s in json.load(open(CLEAN))["clean"]], Path(a.labels), log=lambda s: None, focus=0.0, arrivals=False, seed=a.seed)
    stores.start(a.seed, 64, workers=12)
    torch.manual_seed(a.seed)
    place = Place().to(dev)
    opt = torch.optim.Adam(place.parameters(), 3e-4, eps=1e-8)
    rho, rng, qrng, t0 = None, np.random.default_rng(a.seed), np.random.default_rng(a.seed + 1), time.time()
    log(run, {"phase": "untrained", "place": place_quality(place, 1.0, stores, qrng)})
    own = None
    if a.own:
        with np.load(a.own) as z:
            c, n = z["f"].shape
        own = Replay(c * n, n)
        own.load(a.own)
        log(run, {"phase": "own replay loaded", "path": a.own, "rows": int(c), "bodies": int(n), "t": int(own.t)})
    for u in range(a.updates):
        x, _, _, f = stores.sample(rng, a.batch // 2 if own is not None else a.batch, 64)[:4]
        if own is not None:
            x2, _, _, f2 = own.sample(rng, a.batch - a.batch // 2, 64)[:4]
            x, f = np.concatenate([x, x2]), np.concatenate([f, f2])
        x, f = torch.as_tensor(x, device=dev), torch.as_tensor(f, device=dev)
        with torch.autocast("cuda", torch.bfloat16):
            loss, q, st = place_loss(place, x, f)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(place.parameters(), 100.0)
        opt.step()
        if q is not None:
            rho = float(q) if rho is None else 0.98 * rho + 0.02 * float(q)
        if (u + 1) % 250 == 0:
            log(run, {"phase": "pretrain", "update": u + 1, "minutes": round((time.time() - t0) / 60, 2), "rho": round(rho, 4), "g": round(float(g), 3)} | {k: round(v, 4) for k, v in st.items()})
    log(run, {"phase": "held-out stores", "place": place_quality(place, rho, stores, qrng)})
    torch.save({"place": place.state_dict(), "rho": rho, "updates": a.updates, "stores": [it["store"] for it in stores.items]}, run / "place.pt")
    return place, rho


def dilate(m, w):
    out = m.copy()
    for s in range(1, w + 1):
        out[s:] |= m[:-s]
        out[:-s] |= m[s:]
    return out


def share(x, w=None):
    return round(float(x.sum() if w is None else (x * w).sum()), 4)


def draw(path, lv, pos, valid, pay, level, size=900):
    on = valid & (lv == level)
    if not on.any():
        return
    p = pos[on]
    lo, hi = np.percentile(p[:, [0, 2]], 0.5, 0), np.percentile(p[:, [0, 2]], 99.5, 0)
    s = (size - 40) / max(float((hi - lo).max()), 1.0)
    img = np.full((size, size, 3), 255, np.uint8)
    xy = ((p[:, [0, 2]] - lo) * s + 20).astype(int)
    for q in xy[:: max(1, len(xy) // 60000)]:
        img[np.clip(q[1], 0, size - 1), np.clip(q[0], 0, size - 1)] = (200, 200, 200)
    pp, pv = pos[on & (pay > 0)], pay[on & (pay > 0)]
    for q, v in zip(((pp[:, [0, 2]] - lo) * s + 20).astype(int), pv):
        k = float(np.clip(v / pay.max(), 0, 1))
        cv2.circle(img, (int(q[0]), int(q[1])), 2 + int(3 * k), (int(255 * (1 - k)), 0, int(255 * k)), -1)
    cv2.putText(img, f"level {level}: grey = where bodies were, dots = pays (red = full, blue = habituated)", (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.imwrite(str(path), img)


def audit(a, run, dev, place, rho):
    t0 = time.time()
    z = np.load(a.replay)
    f, tR = z["f"], int(z["t"])
    c, n = f.shape
    D = telemetry(a.telem_run)
    Tt = len(D["level"])
    off = tR - Tt
    ticks = np.arange(tR - c, tR) - off - 1
    if ticks[0] < 0:
        raise SystemExit(f"replay rows reach before the telemetry: first tick {ticks[0]}")
    slots = np.arange(tR - c, tR) % c
    first = f[slots].copy()
    first[0] = True
    act = z["a"][slots]
    x = z["x"]
    phi = torch.empty(c, n, PD, device=dev)
    with torch.no_grad():
        for k in range(0, c, 128):
            phi[k:k + 128] = place(torch.as_tensor(x[slots[k:k + 128]], device=dev))
    del x
    log(run, {"phase": "replay loaded", "rows": int(c), "bodies": int(n), "first_tick": int(ticks[0]), "sessions": int(first.sum()), "seconds": round(time.time() - t0, 1)})
    nov = Novelty(n, Holder(place, rho, dev), a.unit, a.floor, a.habit, a.cap, keep=False, shape=a.shape)
    pay, cnt = np.zeros((c, n), np.float32), np.full((c, n), -1.0, np.float32)
    for k in range(c):
        _, info = nov.step(None, first[k], np.zeros(n, bool), phi=phi[k])
        for i, v, c0, _ in info:
            pay[k, i], cnt[k, i] = v, c0
    lv, pos, ac = D["level"][ticks], D["pos"][ticks], D["action"][ticks].astype(np.int64)
    valid = (ac != 0) & (np.abs(pos).sum(-1) > 0)
    st = stage(lv, pos)
    zone = np.where(lv == 9, np.where(st == 5, 5, 4), np.where(lv == 6, np.where(st == 3, 3, 2), np.where(lv == 16, np.where(st == 1, 1, 0), 6)))
    zone = np.where(valid, zone, -1)
    water = valid & (lv == 16) & ((ac & 0x1C0) == 0x0C0)
    C = act[..., 4:8].any(-1)
    cam = C.copy()
    for k in range(1, 10):
        cam[k:] |= C[:-k]
    newcell = np.zeros((c, n), bool)
    for i in range(n):
        seen = set()
        for k in range(c):
            if first[k, i]:
                seen = set()
            if valid[k, i]:
                key = (int(lv[k, i]), int(pos[k, i, 0] // 400), int(pos[k, i, 1] // 400), int(pos[k, i, 2] // 400))
                if key not in seen:
                    seen.add(key)
                    newcell[k, i] = True
    P = pay > 0
    Pv = P & valid
    near_new, near_pay = dilate(newcell, 30), dilate(P, 30)
    half = np.arange(c)[:, None] >= c // 2
    out = {"phase": "audit", "pays": int(P.sum()), "pay_sum": share(pay), "pays_per_body_min": round(float(P.sum()) / (c * n / 600), 3), "protos": nov.N, "rho": round(rho, 4),
           "water": {"tick_share": round(float(water.sum() / valid.sum()), 4), "pay_count_share": round(float((P & water).sum() / max(Pv.sum(), 1)), 4),
                     "pay_sum_share": round(float(pay[water].sum() / max(pay[valid].sum(), 1e-9)), 4)},
           "camera": {"tick_share": round(float((cam & valid).sum() / valid.sum()), 4), "pay_count_share": round(float((P & cam & valid).sum() / max(Pv.sum(), 1)), 4)},
           "place": {"precision_near_new_cell": round(float(near_new[Pv].mean()), 4), "base_rate_near_new_cell": round(float(near_new[valid].mean()), 4),
                     "recall_new_cells_paid": round(float(near_pay[newcell].mean()), 4), "new_cells": int(newcell.sum())},
           "zones": {}}
    for k, name in enumerate(ZONES):
        m = zone == k
        rows = {}
        for hname, hm in (("first_half", ~half), ("second_half", half)):
            mm = m & hm
            rows[hname] = {"ticks": int(mm.sum()), "pays": int((P & mm).sum()), "pay_per_1000_ticks": round(1000 * float(pay[mm].sum()) / max(int(mm.sum()), 1), 3),
                           "pay_mean": round(float(pay[P & mm].mean()), 4) if (P & mm).any() else None}
        out["zones"][name] = rows
    g2 = out["zones"]["grounds"]["second_half"]["pay_per_1000_ticks"]
    fr = [out["zones"][z]["second_half"] for z in ("painting room", "BoB", "lawn")]
    ft = sum(r["ticks"] for r in fr)
    fpay = sum(r["pay_per_1000_ticks"] * r["ticks"] for r in fr) / max(ft, 1)
    out["frontier_over_grounds_second_half"] = round(fpay / max(g2, 1e-9), 3) if ft else None
    sess = []
    for i in range(n):
        s = np.flatnonzero(first[:, i]).tolist() + [c]
        for a0, b0 in zip(s[:-1], s[1:]):
            if b0 - a0 >= 600:
                sess.append((a0, i, float(pay[a0:b0, i][zone[a0:b0, i] == 0].sum()), float(pay[a0:b0, i][zone[a0:b0, i] >= 3].sum()), int((zone[a0:b0, i] == 4).any())))
    sess.sort()
    q = max(1, len(sess) // 4)
    out["sessions"] = {"n": len(sess), "by_quarter": [{"grounds_pay": round(float(np.mean([x[2] for x in sess[j:j + q]])), 3), "frontier_pay": round(float(np.mean([x[3] for x in sess[j:j + q]])), 3),
                                                        "bob_share": round(float(np.mean([x[4] for x in sess[j:j + q]])), 3)} for j in range(0, len(sess), q)]}
    old = [json.loads(x) for x in open(Path(a.telem_run) / "events.jsonl") if '"paid": true' in x]
    oz = [int(zone[k, e["body"]]) for e in old for k in [e["b"] + off - (tR - c)] if 0 <= k < c]
    out["old_scene_pays_by_zone"] = {name: sum(z_ == j for z_ in oz) for j, name in enumerate(ZONES)} | {"unplaced": sum(z_ < 0 for z_ in oz)}
    rules = {"water": out["water"]["pay_sum_share"] <= out["water"]["tick_share"],
             "camera": out["camera"]["pay_count_share"] <= 1.25 * out["camera"]["tick_share"],
             "place": out["place"]["precision_near_new_cell"] >= out["place"]["base_rate_near_new_cell"] + 0.10 and out["place"]["recall_new_cells_paid"] >= 0.3,
             "frontier": bool(out["frontier_over_grounds_second_half"] is not None and out["frontier_over_grounds_second_half"] >= 3.0)}
    out["rules"], out["pass"] = rules, all(rules.values())
    out["seconds"] = round(time.time() - t0, 1)
    log(run, out)
    for level in (16, 6, 9):
        draw(run / f"pays_level{level}.png", lv, pos, valid, pay, level)
    np.savez(run / "audit_pays.npz", pay=pay, count=cnt, ticks=ticks)


def main():
    ap = argparse.ArgumentParser(description="pretrain the place sense on the stored own play (no labels), then replay a recorded practice run through the place drive and score where it pays with the evaluator's telemetry (evaluation only)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--replay", required=True, help="learner_replay.npz of the practice run")
    ap.add_argument("--telem-run", required=True, help="the run directory holding that practice's telem/ and events.jsonl")
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--unit", type=float, default=0.1)
    ap.add_argument("--floor", type=float, default=0.0)
    ap.add_argument("--habit", type=float, default=30.0)
    ap.add_argument("--shape", default="exp")
    ap.add_argument("--cap", type=int, default=65536)
    ap.add_argument("--own", default="", help="also pretrain on this earlier practice replay of the same lineage (learner_replay.npz), half of each batch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:2")
    a = ap.parse_args()
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    place, rho = pretrain(a, run, dev)
    place.eval()
    audit(a, run, dev, place, rho)


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
