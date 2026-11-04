import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.one import TwoHot, densify, train_loss
from ladder import POST
from landings import telemetry
from one import Frozen, finite_step, load_net, prefetcher, weights_for


@torch.no_grad()
def senses(net, th, ring, D, off, bodies, dev, P=128, W=256):
    lv, pos = D["level"], D["pos"]
    T = lv.shape[0]
    out = []
    for b in bodies:
        for t0 in range(P, T - W, W):
            rows = np.arange(off + t0 - P, off + t0 + W) % ring.c
            g = lambda k: torch.as_tensor(np.ascontiguousarray(getattr(ring, k)[rows, b]))[None].to(dev)
            with torch.autocast("cuda", torch.bfloat16):
                h = net(g("x"), g("a"), g("sc"), g("f"))[0, P:]
                phi = net.prog(h).float()[:, 0].cpu().numpy()
                v = net.values(h, th).min(-1).values.float().cpu().numpy()
            ts = np.arange(t0, t0 + W)
            out.append(np.stack([np.full(W, b), ts, phi, v, lv[ts, b], np.hypot(pos[ts, b, 0] - POST[0], pos[ts, b, 2] - POST[1]), pos[ts, b, 1]], 1))
    return np.concatenate(out)


def read(o, terra):
    rated = np.isfinite(terra)
    vis = []
    for b in np.unique(o[:, 0]):
        ix = np.flatnonzero(o[:, 0] == b)
        on = ix[(o[ix, 4] == 9) & (o[ix, 6] > 700)]
        for seg in np.split(on, np.flatnonzero(np.diff(o[on, 1]) > 30) + 1) if len(on) else []:
            if len(seg) < 100 or o[seg, 5].std() < 150:
                continue
            r = seg[rated[seg]]
            ok = len(r) >= 5 and o[r, 2].std() > 0 and terra[r].std() > 0
            vis.append((np.corrcoef(o[seg, 2], o[seg, 5])[0, 1], np.corrcoef(o[seg, 3], o[seg, 5])[0, 1], np.corrcoef(o[r, 2], o[r, 5])[0, 1] if ok else np.nan,
                        np.corrcoef(terra[r], o[r, 5])[0, 1] if ok else np.nan))
    vis = np.array(vis)
    pl = (o[:, 4] == 9) & (o[:, 6] > 700)
    step = np.diff(o[:, 2])[pl[1:] & pl[:-1] & (np.diff(o[:, 1]) == 1)]
    bands = {}
    for lo, hi in ((0, 150), (150, 300), (300, 600), (600, 1000), (1000, 1500), (1500, 2500)):
        m = pl & (o[:, 5] >= lo) & (o[:, 5] < hi)
        bands[f"{lo}-{hi}"] = {"rows": int(m.sum()), "phi": round(float(o[m, 2].mean()), 3) if m.any() else None, "value": round(float(o[m, 3].mean()), 4) if m.any() else None}
    med = lambda k: round(float(np.nanmedian(vis[:, k])), 3) if len(vis) else None
    return {"visits": len(vis), "phi_vs_distance_all_frames": med(0), "value_vs_distance": med(1), "phi_vs_distance_rated_frames": med(2), "terra_vs_distance_rated_frames": med(3),
            "phi_step_sd": round(float(step.std()), 4), "phi_sd": round(float(o[pl, 2].std()), 4), "bands": bands}


def main():
    ap = argparse.ArgumentParser(description="does the progress sense rise toward the frontier on frames Terra never rated? fine-tune on own replay, read held-out bodies against telemetry (evaluation only)")
    ap.add_argument("--replay", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--telem-run", required=True)
    ap.add_argument("--off", type=int, default=-1, help="the replay row of the telemetry's first tick; -1 reads it from the run's meta.json")
    ap.add_argument("--dense", type=int, default=1)
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save", default="")
    ap.add_argument("--held", type=int, default=28)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    if a.off < 0:
        a.off = int(json.load(open(Path(a.telem_run) / "meta.json"))["off"])
    ring = Frozen(a.replay, "-")
    terra_rt = ring.rt.copy()
    filled = densify(ring) if a.dense else 0
    net, s = load_net(a.ckpt, dev)
    th = TwoHot().to(dev)
    D = telemetry(a.telem_run)
    bodies = list(range(a.held, ring.n))
    terra = lambda o: terra_rt[(a.off + o[:, 1].astype(np.int64)) % ring.c, o[:, 0].astype(np.int64)].astype(np.float32)
    o0 = senses(net, th, ring, D, a.off, bodies, dev)
    out = {"dense": a.dense, "filled_rows": int(filled), "rated_rows": int(np.isfinite(terra_rt.astype(np.float32)).sum()), "before": read(o0, terra(o0))}
    print(json.dumps(out), flush=True)
    if a.minutes <= 0:
        json.dump(out, open(a.out, "w"), indent=1)
        return
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01, eps=1e-6)
    w = weights_for(argparse.Namespace(cons_w=20.0, kl=0.5))
    batches = prefetcher([ring], np.array([1.0]), a.seed, a.bs, 128 + 256, np.arange(a.held), dev)
    t0, u, t_log, acc = time.time(), 0, time.time(), {}
    while time.time() - t0 < a.minutes * 60:
        bt = next(batches)
        with torch.autocast("cuda", torch.bfloat16):
            loss, st = train_loss(net, th, bt, 128, w, S=16, KD=17, pi_on=True)
        if finite_step(net, opt, loss) is None:
            continue
        u += 1
        acc["prog"] = acc.get("prog", 0.0) + st["prog"]
        if time.time() - t_log >= 120:
            print(json.dumps({"minutes": round((time.time() - t0) / 60, 1), "updates": u, "prog": round(acc["prog"] / max(u, 1), 4)}), flush=True)
            t_log = time.time()
    net.eval()
    o1 = senses(net, th, ring, D, a.off, bodies, dev)
    out |= {"updates": u, "after": read(o1, terra(o1))}
    json.dump(out, open(a.out, "w"), indent=1)
    if a.save:
        torch.save({"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "updates": int(s.get("updates", 0)) + u}, a.save)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
