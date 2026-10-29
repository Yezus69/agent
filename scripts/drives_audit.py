import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.drives import Frontier, Gate, Place2, place_loss2
from couch.agent.squirrel import Place, Replay, Stores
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


def pretrain(a, run, dev, own):
    stores = Stores([str(MAIN / s["store"]) for s in json.load(open(CLEAN))["clean"]], Path(a.labels), log=lambda s: None, focus=0.0, arrivals=False, seed=a.seed)
    stores.start(a.seed, 64, workers=12)
    torch.manual_seed(a.seed)
    place = Place2().to(dev)
    opt = torch.optim.Adam(place.parameters(), 3e-4, eps=1e-8)
    rho, rng, qrng, t0 = None, np.random.default_rng(a.seed), np.random.default_rng(a.seed + 1), time.time()
    for u in range(a.updates):
        x, p, _, f = stores.sample(rng, a.batch // 2, 64)[:4]
        x2, p2, _, f2 = own.sample(rng, a.batch - a.batch // 2, 64)[:4]
        x, p, f = (torch.as_tensor(np.concatenate([u_, v_]), device=dev) for u_, v_ in ((x, x2), (p, p2), (f, f2)))
        with torch.autocast("cuda", torch.bfloat16):
            loss, q, st = place_loss2(place, x, f, p.long())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(place.parameters(), 100.0)
        opt.step()
        if q is not None:
            rho = float(q) if rho is None else 0.98 * rho + 0.02 * float(q)
        if (u + 1) % 250 == 0:
            log(run, {"phase": "pretrain", "update": u + 1, "minutes": round((time.time() - t0) / 60, 2), "rho": round(rho, 4), "g": round(float(g), 3)} | {k: round(v, 4) for k, v in st.items()})
    log(run, {"phase": "held-out stores", "place": place_quality(place, rho, stores, qrng)})
    torch.save({"place": place.state_dict(), "rho": rho, "updates": a.updates, "kind": "v2"}, run / "place.pt")
    return place, rho


def drive(name, place, rho, x, act, first, dark, half, dev, gated):
    c, n = first.shape
    fr = Frontier(n, Holder(place, rho, dev), 1.0, 131072, keep=False)
    gate = Gate(n)
    pay = np.zeros((c, n), np.float32)
    prev = np.zeros((n, act.shape[-1]), np.uint8)
    prev[:, 0] = 12
    with torch.no_grad():
        for k in range(c):
            tok = torch.as_tensor(x[k], device=dev)
            g = gate.step(act[k], first[k], dark[k])
            p, _ = fr.step(tok, (g if gated else ~dark[k]) & (k >= half), live=~dark[k])
            pay[k] = p
    return pay, fr.N


def audit(a, run, dev, places):
    t0 = time.time()
    z = np.load(a.replay)
    f, tR = z["f"], int(z["t"])
    c, n = f.shape
    D = telemetry(a.telem_run)
    off = tR - len(D["level"])
    ticks = np.arange(tR - c, tR) - off - 1
    slots = np.arange(tR - c, tR) % c
    first = f[slots].copy()
    first[0] = True
    act = z["a"][slots]
    x = z["x"][slots]
    lv, pos, ac = D["level"][ticks], D["pos"][ticks], D["action"][ticks].astype(np.int64)
    valid = (ac != 0) & (np.abs(pos).sum(-1) > 0)
    dark = ~valid
    st = stage(lv, pos)
    zone = np.where(lv == 9, np.where(st == 5, 5, 4), np.where(lv == 6, np.where(st == 3, 3, 2), np.where(lv == 16, np.where(st == 1, 1, 0), 6)))
    zone = np.where(valid, zone, -1)
    water = valid & ((ac & 0x1C0) == 0x0C0)
    C = act[..., 4:8].any(-1)
    cam50 = C.copy()
    for k in range(1, 50):
        cam50[k:] |= C[:-k]
    half = c // 2
    seen, new = set(), np.zeros((c, n), bool)
    for k in range(c):
        for i in np.flatnonzero(valid[k]):
            key = (int(lv[k, i]), int(pos[k, i, 0] // 400), int(pos[k, i, 1] // 400), int(pos[k, i, 2] // 400))
            if key not in seen:
                seen.add(key)
                new[k, i] = k >= half
    near_new = new.copy()
    for s_ in range(1, 31):
        near_new[s_:] |= new[:-s_]
    log(run, {"phase": "replay loaded", "rows": int(c), "bodies": int(n), "first_tick": int(ticks[0]), "seconds": round(time.time() - t0, 1),
              "valid_share": round(float(valid.mean()), 4), "camera_tick_share": round(float(C.mean()), 4)})
    sec = np.arange(c)[:, None] >= half
    for name, place, rho, gated in places:
        t1 = time.time()
        pay, protos = drive(name, place, rho, x, act, first, dark, half, dev, gated)
        P = (pay > 0) & valid & sec
        V = valid & sec
        out = {"phase": "audit", "arm": name, "gated": gated, "rho": round(rho, 4), "protos": protos, "pays": int(P.sum()), "pays_per_body_min": round(float(P.sum()) / (V.sum() / 600), 3),
               "camera50": {"pay_share": round(float((P & cam50).sum() / max(P.sum(), 1)), 4), "tick_share": round(float((V & cam50).sum() / V.sum()), 4)},
               "water": {"pay_share": round(float((P & water).sum() / max(P.sum(), 1)), 4), "tick_share": round(float((V & water).sum() / V.sum()), 4)},
               "truly_new": {"precision": round(float(near_new[P].mean()), 4) if P.any() else None, "base_rate": round(float(near_new[V].mean()), 4),
                             "recall": round(float(np.mean([P[max(0, k - 30):k + 31, i].any() for k, i in zip(*np.nonzero(new))])), 4) if new.any() else None, "new_cells": int(new.sum())},
               "zones": {}}
        for j, zn in enumerate(ZONES):
            m = (zone == j) & sec
            out["zones"][zn] = {"ticks": int(m.sum()), "pays": int((P & m).sum()), "per_1000_ticks": round(1000 * float((P & m).sum()) / max(int(m.sum()), 1), 3)}
        g = out["zones"]["grounds"]["per_1000_ticks"]
        fr_t = sum(out["zones"][zn]["ticks"] for zn in ("painting room", "BoB", "lawn"))
        fr_p = sum(out["zones"][zn]["pays"] for zn in ("painting room", "BoB", "lawn"))
        out["frontier_over_grounds"] = round((1000 * fr_p / max(fr_t, 1)) / max(g, 1e-9), 3) if fr_t else None
        out["rules"] = {"camera": out["camera50"]["pay_share"] <= 1.25 * out["camera50"]["tick_share"], "water": out["water"]["pay_share"] <= out["water"]["tick_share"],
                        "truly_new": bool(out["truly_new"]["precision"] is not None and out["truly_new"]["precision"] >= out["truly_new"]["base_rate"] + 0.15),
                        "frontier": bool(out["frontier_over_grounds"] is not None and out["frontier_over_grounds"] >= 3.0)}
        out["pass"], out["seconds"] = all(out["rules"].values()), round(time.time() - t1, 1)
        log(run, out)
        np.savez(run / f"pays_{name}.npz", pay=pay, ticks=ticks)
    stillw = []
    run_ = np.zeros(n, int)
    for k in range(c):
        s_ = (act[k, :, 0] == 12) & ~act[k, :, 1:4].any(-1) & ~first[k]
        run_ = np.where(s_, run_ + 1, 0)
        for i in np.flatnonzero(run_ == 12):
            stillw.append((k - 8, k, i, bool(C[k - 8:k + 1, i].any())))
    for name, place, rho, _ in places:
        with torch.no_grad():
            d_still, d_cam, disp = [], [], []
            for k0, k1, i, cam in stillw[:4000]:
                p0, p1 = place(torch.as_tensor(np.stack([x[k0, i], x[k1, i]]), device=dev))
                (d_cam if cam else d_still).append(float((p0 - p1).norm()))
                if valid[k0, i] and valid[k1, i]:
                    disp.append(float(np.linalg.norm(pos[k1, i] - pos[k0, i])))
            mv = []
            for _ in range(2000):
                k0, i = int(np.random.randint(10, c - 10)), int(np.random.randint(n))
                if not first[k0:k0 + 9, i].any() and (act[k0 + 1:k0 + 9, i, 0] != 12).all():
                    p0, p1 = place(torch.as_tensor(np.stack([x[k0, i], x[k0 + 8, i]]), device=dev))
                    mv.append(float((p0 - p1).norm()))
        log(run, {"phase": "invariance", "arm": name, "rho": round(rho, 4), "still_windows": len(d_still), "still_cam_windows": len(d_cam),
                  "d_still_mean": round(float(np.mean(d_still)), 4) if d_still else None, "d_still_cam_mean": round(float(np.mean(d_cam)), 4) if d_cam else None,
                  "d_still_cam_over_rho": round(float(np.mean(np.array(d_cam) > rho)), 4) if d_cam else None, "d_moving8_mean": round(float(np.mean(mv)), 4) if mv else None,
                  "true_displacement_still_median_u": round(float(np.median(disp)), 1) if disp else None})


def main():
    ap = argparse.ArgumentParser(description="pretrain the width-pooled place sense with reafference positives, then replay a recorded practice run through the gated frontier drive and score where it pays with the evaluator's telemetry (evaluation only)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--telem-run", required=True)
    ap.add_argument("--own", required=True, help="an earlier practice replay of the same lineage for half of each pretraining batch (not the audited one)")
    ap.add_argument("--old-place", required=True, help="the earlier place sense (scripts/novelty_audit.py output) for the comparison arms")
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    with np.load(a.own) as z:
        cc, nn_ = z["f"].shape
    own = Replay(cc * nn_, nn_)
    own.load(a.own)
    log(run, {"phase": "own replay loaded", "path": a.own, "rows": int(cc), "bodies": int(nn_), "t": int(own.t)})
    place, rho = pretrain(a, run, dev, own)
    place.eval()
    del own
    s = torch.load(a.old_place, map_location=dev, weights_only=False)
    old = Place().to(dev)
    old.load_state_dict(s["place"])
    old.eval()
    audit(a, run, dev, [("old_ungated", old, float(s["rho"]), False), ("old_gated", old, float(s["rho"]), True), ("v2_gated", place, rho, True)])


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
