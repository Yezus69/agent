import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.squirrel import load, onehot, tokens
from ladder import stage
from landings import telemetry

ZONES = ("grounds", "door", "castle", "painting room", "BoB", "lawn", "other")


@torch.no_grad()
def errors(ag, x, a, f, k, burn=16, seed=0):
    dev = ag.dev
    x, A, f = torch.as_tensor(x, device=dev), onehot(torch.as_tensor(a, device=dev)), torch.as_tensor(f, device=dev)
    B, T = f.shape
    with ag.amp():
        h, z, post, prior = ag.observe_seq(x, A, f)
    tok = tokens(x).float()
    e1 = torch.full((B, T), float("nan"), device=dev)
    ek = torch.full((B, T), float("nan"), device=dev)
    dis = torch.full((B, T), float("nan"), device=dev)
    g = torch.Generator(device=dev).manual_seed(seed)
    with ag.amp():
        for t in range(burn, T):
            u = torch.rand(B, ag.rssm.stoch, 1, generator=g, device=dev)
            zp = ag.rssm.sample(prior[:, t], u)
            e1[:, t] = ((ag.dec(torch.cat([h[:, t], zp], -1)).float() - tok[:, t]) ** 2).mean((-3, -2, -1))
            if t + 1 < T:
                dis[:, t] = ag.ens.disag(torch.cat([h[:, t], z[:, t], A[:, t + 1]], -1)).float()
            if t + k < T:
                hh, zz = h[:, t], z[:, t]
                for s in range(1, k + 1):
                    hh = ag.rssm.step(hh, zz, A[:, t + s])
                    zz = ag.rssm.sample(ag.rssm.prior(hh), torch.rand(B, ag.rssm.stoch, 1, generator=g, device=dev))
                ek[:, t] = ((ag.dec(torch.cat([hh, zz], -1)).float() - tok[:, t + k]) ** 2).mean((-3, -2, -1))
    fc = f.float().cumsum(1)
    for t in range(T):
        lo = max(0, t - burn)
        e1[:, t] = torch.where(fc[:, t] - fc[:, lo] > 0, torch.nan, e1[:, t])
        if t + k < T:
            ek[:, t] = torch.where(fc[:, t + k] - fc[:, lo] > 0, torch.nan, ek[:, t])
    return e1.cpu().numpy(), ek.cpu().numpy(), dis.cpu().numpy()


def summary(v, masks):
    out = {}
    for name, m in masks.items():
        w = v[m & np.isfinite(v)]
        out[name] = {"n": int(len(w)), "mean": round(float(w.mean()), 6) if len(w) else None}
    return out


def main():
    ap = argparse.ArgumentParser(description="offline learning-progress audit: prediction error of an older and a newer checkpoint of one lineage on play neither has trained on, scored by the evaluator's telemetry (evaluation only; nothing trains)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--telem-run", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--lo", type=int, required=True, help="first run tick of the fresh data")
    ap.add_argument("--hi", type=int, required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    t0 = time.time()
    z = np.load(a.replay)
    f_all, tR = z["f"], int(z["t"])
    c, n = f_all.shape
    D = telemetry(a.telem_run)
    off = tR - len(D["level"])
    rows = np.arange(a.lo, a.hi) + off
    if rows[0] < tR - c or rows[-1] >= tR or rows[0] - off - 1 < 0:
        raise SystemExit("data window outside the replay")
    slots = rows % c
    x, act, f = z["x"][slots], z["a"][slots], f_all[slots].copy()
    f[0] = True
    ticks = rows - off - 1
    lv, pos, ac = D["level"][ticks], D["pos"][ticks], D["action"][ticks].astype(np.int64)
    valid = (ac != 0) & (np.abs(pos).sum(-1) > 0)
    st = stage(lv, pos)
    zone = np.where(lv == 9, np.where(st == 5, 5, 4), np.where(lv == 6, np.where(st == 3, 3, 2), np.where(lv == 16, np.where(st == 1, 1, 0), 6)))
    zone = np.where(valid, zone, -1)
    water = valid & ((ac & 0x1C0) == 0x0C0)
    C = act[..., 4:8].any(-1)
    cam = C.copy()
    for s in range(1, 10):
        cam[s:] |= C[:-s]
    obj = valid & (((ac & 0x1C0) == 0x180) | ((ac & 0x1FF) == 0x03C) | ((ac & 0x1C0) == 0x100))
    print(json.dumps({"phase": "data", "ticks": [int(a.lo), int(a.hi)], "bodies": int(n), "seconds": round(time.time() - t0, 1)}), flush=True)
    res = {}
    for name, path in (("old", a.old), ("new", a.new)):
        ag = load(path, n, dev, learn=False)
        ag.eval()
        E1, EK, DS = (np.full((len(rows), n), np.nan, np.float32) for _ in range(3))
        T, step = 96, 64
        for s0 in range(0, len(rows) - T + 1, step):
            xb, ab, fb = (np.ascontiguousarray(np.swapaxes(v[s0:s0 + T], 0, 1)) for v in (x, act, f))
            e1, ek, ds = errors(ag, xb, ab, fb, a.k)
            for arr, src in ((E1, e1), (EK, ek), (DS, ds)):
                blk = arr[s0 + 32:s0 + T]
                arr[s0 + 32:s0 + T] = np.where(np.isfinite(blk), blk, src.T[32:])
        res[name] = (E1, EK, DS)
        print(json.dumps({"phase": "model", "name": name, "updates": ag.updates, "seconds": round(time.time() - t0, 1)}), flush=True)
        del ag
        torch.cuda.empty_cache()
    lp1, lpk = res["old"][0] - res["new"][0], res["old"][1] - res["new"][1]
    masks = {zn: zone == j for j, zn in enumerate(ZONES)} | {"water": water, "dry": valid & ~water, "camera10": valid & cam, "no_camera": valid & ~cam, "object_dialog": obj, "all": valid}
    out = {"phase": "lp", "k": a.k, "lp1": summary(lp1, masks), "lpk": summary(lpk, masks), "err1_new": summary(res["new"][0], masks), "errk_new": summary(res["new"][1], masks),
           "disagreement_new": summary(res["new"][2], masks)}
    bodies = []
    for i in range(n):
        m = np.isfinite(lpk[:, i]) & valid[:, i]
        if m.sum() > 100:
            bodies.append(float(lpk[m, i].mean()))
    out["lpk_body_means"] = {"n": len(bodies), "mean": round(float(np.mean(bodies)), 6), "positive_share": round(float(np.mean(np.array(bodies) > 0)), 3)} if bodies else None
    print(json.dumps(out), flush=True)
    with open(run / "lp_audit.jsonl", "a") as fh:
        fh.write(json.dumps(out | {"old": a.old, "new": a.new}) + "\n")
    np.savez(run / "lp_audit.npz", lp1=lp1, lpk=lpk, err1_new=res["new"][0], errk_new=res["new"][1], dis_new=res["new"][2], zone=zone, water=water, cam=cam, ticks=ticks)


if __name__ == "__main__":
    main()
