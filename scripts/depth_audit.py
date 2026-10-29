import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from couch.agent.squirrel import BURN, load, onehot
from couch.agent.surgery import spearman
from ladder import zone
from landings import telemetry

ZN = ("grounds", "door", "castle", "painting room", "BoB", "BoB 2 km", "BoB 5 km", "lawn")


def seqs(rp, rng, B, T, bodies):
    lo = max(0, rp.t - rp.c)
    s = rng.integers(lo, rp.t - T + 1, B)
    e = rng.choice(bodies, B)[:, None]
    k = (s[:, None] + np.arange(T)) % rp.c
    return rp.x[k, e], rp.a[k, e], rp.f[k, e], rp.el[k, e]


def train(ag, rp, heads, updates, bodies, log, B=32, T=64):
    rng, t0 = np.random.default_rng(5), time.time()
    opts = {k: torch.optim.Adam(h.parameters(), 3e-4, eps=1e-8) for k, h in heads.items()}
    for u in range(updates):
        x, a, f, el = seqs(rp, rng, B, T, bodies)
        with torch.no_grad(), ag.amp():
            h, z, _, _ = ag.observe_seq(torch.as_tensor(x, device=ag.dev), onehot(torch.as_tensor(a, device=ag.dev)), torch.as_tensor(f, device=ag.dev))
        feat = torch.cat([h, z], -1).float()
        el = torch.as_tensor(el, device=ag.dev).clone()
        el[:, :BURN] = -1
        stats = {}
        for name, head in heads.items():
            tgt = el
            if name == "shuffled":
                ok = el >= 0
                tgt = el.clone()
                tgt[ok] = el[ok][torch.randperm(int(ok.sum()), device=ag.dev)]
            ag.deep = head
            with ag.amp():
                loss, st = ag.depth_loss(feat, tgt)
            opts[name].zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 100.0)
            opts[name].step()
            stats[name] = {k: round(v, 4) for k, v in st.items()}
        if (u + 1) % 250 == 0:
            log({"phase": "train", "update": u + 1, "minutes": round((time.time() - t0) / 60, 2)} | stats)


@torch.no_grad()
def phis(ag, rp, head, C=512, burn=32, bodies=16):
    ag.deep = head
    k = rp.order()
    R = len(k)
    ph = np.zeros((R, rp.n), np.float32)
    for b0 in range(0, rp.n, bodies):
        bs = np.arange(b0, min(rp.n, b0 + bodies))
        for s in range(0, R, C):
            lo, hi = max(0, s - burn), min(R, s + C)
            kk = k[lo:hi][:, None]
            x, a, f = rp.x[kk, bs[None]].swapaxes(0, 1), rp.a[kk, bs[None]].swapaxes(0, 1), rp.f[kk, bs[None]].swapaxes(0, 1).copy()
            f[:, 0] = True
            with ag.amp():
                h, z, _, _ = ag.observe_seq(torch.as_tensor(x, device=ag.dev), onehot(torch.as_tensor(a, device=ag.dev)), torch.as_tensor(f, device=ag.dev))
                p = ag.phi(torch.cat([h, z], -1).float()).float().cpu().numpy()
            ph[s:hi, bs] = p[:, s - lo:].T
    return ph


def score(ph, el, Z, water, cam, move, dead, first, mask):
    out = {"rows": int(mask.sum())}
    d = np.zeros_like(ph)
    d[1:] = np.where(first[1:], np.nan, ph[1:] - ph[:-1])
    by = {}
    for j, name in enumerate(ZN):
        m = mask & (Z == j)
        if m.sum() >= 200:
            dd = d[m]
            by[name] = {"rows": int(m.sum()), "phi_median": round(float(np.median(ph[m])), 3), "phi_p10": round(float(np.percentile(ph[m], 10)), 3),
                        "elapsed_median_min": round(float(np.median(el[m])) * 0.1 / 60, 3), "elapsed_p10_min": round(float(np.percentile(el[m], 10)) * 0.1 / 60, 3),
                        "net_dphi_per_1000": round(1000 * float(np.nanmean(dd)), 4), "pos_dphi_per_1000": round(1000 * float(np.nanmean(np.clip(dd, 0, None))), 4)}
    out["zones"] = by
    ok = mask & (Z >= 0)
    rank = np.minimum(Z, 4)
    out["spearman_phi_zone"] = spearman(ph[ok], rank[ok]) if ok.sum() > 2 else None
    out["spearman_phi_elapsed"] = spearman(ph[mask & (el >= 0)], el[mask & (el >= 0)])
    for name, m in (("water", mask & water), ("dry_grounds", mask & ~water & (Z == 0)), ("camera_only", mask & cam), ("moving", mask & move)):
        out[name] = {"rows": int(m.sum()), "net_dphi_per_1000": round(1000 * float(np.nanmean(d[m])), 4) if m.any() else None,
                     "abs_dphi_per_1000": round(1000 * float(np.nanmean(np.abs(d[m]))), 4) if m.any() else None}
    after = np.zeros_like(dead)
    for k in range(1, 51):
        after[k:] |= dead[:-k]
    nd = int((dead & mask).sum())
    out["deaths"] = nd
    out["dphi_sum_50_after_death_per_death"] = round(float(np.nansum(np.where(after & mask, d, 0.0))) / max(nd, 1), 4)
    top = mask & (ph >= np.percentile(ph[mask], 99))
    out["top1pct_phi_zones"] = {name: int((top & (Z == j)).sum()) for j, name in enumerate(ZN)} | {"water": int((top & water).sum())}
    return out, d


def main():
    ap = argparse.ArgumentParser(description="offline depth audit: train the depth head on 3/4 of a recorded replay's bodies, score the rest against the evaluator's telemetry (evaluation only)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--telem-run", required=True)
    ap.add_argument("--run", default="..")
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--q", type=float, default=0.1)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    out_path = run / "depth_audit.jsonl"

    def log(row):
        print(json.dumps(row), flush=True)
        with open(out_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    ag = load(a.ckpt, 32, dev, learn=True, replay=True, depth=1.0, depth_q=a.q)
    rp = ag.replay
    rp.drop_arrivals()
    n = rp.n
    held = np.arange(n) % 4 == 3
    log({"phase": "load", "replay_t": rp.t, "rows": int(min(rp.t, rp.c)), "bodies": n, "held_bodies": np.flatnonzero(held).tolist(), "el_known_share": round(float((rp.el >= 0).mean()), 4)})
    heads = {"depth": ag.deep, "shuffled": copy.deepcopy(ag.deep)}
    train(ag, rp, heads, a.updates, np.flatnonzero(~held), log)
    k = rp.order()
    el, f, dead, act = rp.el[k], rp.f[k], rp.dead[k], rp.a[k]
    D = telemetry(a.telem_run)
    T = len(D["level"])
    tR = rp.t
    rows = np.arange(tR - len(k), tR)
    tk = rows - (tR - T) - 1
    okt = (tk >= 0) & (tk < T)
    Z = np.full(el.shape, -1)
    water = np.zeros(el.shape, bool)
    lv, pos, ac = D["level"][tk[okt]], D["pos"][tk[okt]], D["action"][tk[okt]].astype(np.int64)
    Z[okt] = zone(lv, pos, ac)
    water[okt] = (ac != 0) & ((ac & 0x1C0) == 0x0C0)
    cam = act[..., 4:8].any(-1) & (act[..., 0] == 12)
    move = ~act[..., 4:8].any(-1) & (act[..., 0] != 12)
    log({"phase": "join", "telemetry_ticks": T, "joined_rows": int(okt.sum()), "zone_rows": {name: int((Z == j).sum()) for j, name in enumerate(ZN)}, "water_rows": int(water.sum())})
    res = {}
    for name, head in heads.items():
        ph = phis(ag, rp, head)
        for part, m in (("held", np.broadcast_to(held[None], el.shape)), ("train", np.broadcast_to(~held[None], el.shape))):
            sc, _ = score(ph, el, Z, water, cam, move, dead, f, m & okt[:, None])
            res[f"{name}_{part}"] = sc
            log({"phase": "score", "head": name, "bodies": part} | sc)
        if name == "depth":
            np.save(run / "phi.npy", ph)
    h = res["depth_held"]
    zs = h["zones"]
    order = [zs[z]["phi_median"] for z in ("grounds", "castle", "painting room", "BoB") if z in zs]
    rules = {"order": bool(len(order) >= 3 and all(x < y for x, y in zip(order, order[1:]))), "order_zones": [z for z in ("grounds", "castle", "painting room", "BoB") if z in zs],
             "water": bool(h["water"]["net_dphi_per_1000"] is not None and h["dry_grounds"]["net_dphi_per_1000"] is not None and h["water"]["net_dphi_per_1000"] <= h["dry_grounds"]["net_dphi_per_1000"]),
             "camera": bool(h["camera_only"]["abs_dphi_per_1000"] is not None and h["camera_only"]["abs_dphi_per_1000"] <= h["moving"]["abs_dphi_per_1000"]),
             "death": bool(h["dphi_sum_50_after_death_per_death"] <= 0.0),
             "progress": bool(all(zs.get(z, {}).get("net_dphi_per_1000", -1e9) > zs.get("grounds", {}).get("net_dphi_per_1000", 1e9) for z in ("painting room", "BoB") if z in zs)),
             "control_flat": bool(not (lambda zz: len(zz) >= 3 and all(x < y for x, y in zip(zz, zz[1:])))([res["shuffled_held"]["zones"][z]["phi_median"] for z in ("grounds", "castle", "painting room", "BoB") if z in res["shuffled_held"]["zones"]]))}
    rules["pass"] = all(rules[k] for k in ("order", "water", "camera", "death", "progress", "control_flat"))
    log({"phase": "rules"} | rules)


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
