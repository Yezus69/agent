import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import one as drv
from couch.agent.one import SIL, STICK, eff_of, fetch, state
from ladder import POST
from landings import telemetry

GP, GP_LAND, AIR = 0x008008A9, 0x0080023C, 0x800


def runs(m):
    x = np.r_[False, m, False].astype(np.int8)
    d = np.diff(x)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def auc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    if not len(p) or not len(n):
        return None
    return round(float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean()), 3)


def states(run):
    D = telemetry(str(run))
    lv, pos, act = D["level"], D["pos"], D["action"].astype(np.int64)
    course = lv == 9
    dp = np.where(course, np.hypot(pos[..., 0] - POST[0], pos[..., 2] - POST[1]), np.inf)
    air = (act & AIR) > 0
    return {"dp": dp, "y": pos[..., 1], "air": air, "act": act, "lit": lv > 0, "top": (dp < 60) & (pos[..., 1] > 950), "ground_top": (dp < 60) & (pos[..., 1] > 900) & ~air,
            "land": (act == GP_LAND) & (dp < 60) & (pos[..., 1] > 800), "gp": act == GP}


def archived_pads(run):
    files = sorted(glob.glob(str(run / "archive" / "a*.npz")), key=lambda f: int(Path(f).stem[1:]))
    t0 = min(int(Path(f).stem[1:]) for f in glob.glob(str(run / "telem" / "t*.npz")))
    if not files or int(Path(files[0]).stem[1:]) != t0:
        return None
    out, nxt = [], t0
    for f in files:
        if int(Path(f).stem[1:]) != nxt:
            break
        out.append(np.load(f)["act"])
        nxt += len(out[-1])
    return np.concatenate(out)


def behaviour(run, S):
    pads = archived_pads(run)
    if pads is None:
        return None
    T = min(len(pads), S["top"].shape[0])
    A, Z, stick = pads[:T, :, 1] > 0, pads[:T, :, 3] > 0, pads[:T, :, 0] != 12
    first, after, delay = Counter(), Counter(), {True: [], False: []}
    for b in range(S["top"].shape[1]):
        for s, e in runs(S["ground_top"][:T, b]):
            if e - s < 2:
                continue
            f, ft = "none", None
            for t in range(s + 1, min(e + 1, T)):
                if A[t, b] or Z[t, b] or stick[t, b]:
                    f, ft = ("A" if A[t, b] else "Z" if Z[t, b] else "stick"), t
                    break
            land = bool(S["land"][min(e, T - 1):min(T, e + 25), b].any())
            first[f"{f} {'landed' if land else 'missed'}"] += 1
            if f == "A":
                w = slice(ft, min(T, ft + 25))
                zp = np.flatnonzero(Z[ft + 1:min(T, ft + 25), b])
                hit = bool(S["land"][w, b].any())
                after["pound landed" if hit else "pound started off the post" if S["gp"][w, b].any() else "Z pressed, no pound" if len(zp) else "no Z"] += 1
                if len(zp):
                    delay[hit].append((zp[0] + 1) / 10)
    stays = sum(first.values())
    landed = sum(v for k, v in first.items() if k.endswith("landed"))
    z_first = sum(v for k, v in first.items() if k.startswith("Z"))
    return {"stays_on_top": stays, "stays_landing_a_pound": landed, "landing_share": round(landed / max(stays, 1), 3), "z_first_share": round(z_first / max(stays, 1), 3),
            "first_press": dict(first), "after_a_first": dict(after), "a_to_z_s_median": {("landed" if k else "missed"): (round(float(np.median(v)), 2) if v else None) for k, v in delay.items()}}


def centroid_auc(hs, lab, bd):
    tr = bd < 24
    if not (tr & lab).any() or not (tr & ~lab).any():
        return None
    mu, sd = hs[tr].mean(0), hs[tr].std(0) + 1e-4
    zs = (hs - mu) / sd
    score = zs[~tr] @ (zs[tr & lab].mean(0) - zs[tr & ~lab].mean(0))
    return auc(score[lab[~tr]], score[~lab[~tr]])


def body_sense(net, ring, S, off, lo, hi, dev, P=128, L=128, n=64, seed=0):
    rng = np.random.default_rng(seed)
    B = S["air"].shape[1]
    s0 = rng.integers(lo, hi - L, n)
    bb = rng.integers(0, B, n)
    hs, lab, bd = [], [], []
    for i in range(0, n, 16):
        bt = fetch(ring, s0[i:i + 16] + off - P, bb[i:i + 16], P + L, dev)
        with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            h = state(net, bt, bt["x"].shape[1]).float().cpu().numpy()
        for j in range(len(bt["x"])):
            t = s0[i + j] + np.arange(L)
            ok = S["lit"][t, bb[i + j]]
            hs.append(h[j, P:P + L][ok]); lab.append(S["air"][t, bb[i + j]][ok]); bd.append(np.full(int(ok.sum()), bb[i + j]))
    return centroid_auc(np.concatenate(hs), np.concatenate(lab), np.concatenate(bd))


def policy(run, S, nets, dev):
    ring = drv.Frozen(str(run / "learner_replay.npz"))
    off = json.load(open(run / "meta.json"))["off"]
    T = S["top"].shape[0]
    lo, hi = max(0, ring.meta[0] - ring.c - off + 200), min(T - 2, ring.meta[0] - off - 2)
    eps = [(b, s, e) for b in range(S["top"].shape[1]) for s, e in runs(S["top"][:, b]) if lo <= s and e < hi]
    out, P = {"episodes": len(eps)}, 128
    for path in nets:
        net, _ = drv.load_net(path, dev)
        everywhere = body_sense(net, ring, S, off, lo, hi, dev)
        pz, air, hs, bd, imit = [], [], [], [], []
        for i in range(0, len(eps), 16):
            ch = eps[i:i + 16]
            L = max(e - s for _, s, e in ch) + 1
            bt = fetch(ring, np.array([s + off - P for _, s, _ in ch]), np.array([b for b, _, _ in ch]), P + L, dev)
            with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                h = state(net, bt, bt["x"].shape[1]).float()
                z = torch.sigmoid(net.act(h, eff_of(bt["a"][:, :h.shape[1]])).float()[..., STICK + 2]).cpu().numpy()
            h = h.cpu().numpy()
            for j, (b, s, e) in enumerate(ch):
                for t in range(s, e):
                    pz.append(z[j, P + t - s]); air.append(bool(S["air"][t, b])); hs.append(h[j, P + t - s]); bd.append(b)
                    imit.append(bool((ring.ev[(t + off + 1 + np.arange(SIL)) % ring.c, b] > 1.5).any()))
        pz, air, hs, bd, im = np.array(pz), np.array(air), np.array(hs), np.array(bd), np.array(imit)
        nt = ~im
        out[str(path)] = {"ticks": int(len(pz)), "ticks_not_imitated": int(nt.sum()), "p_z_airborne": round(float(pz[air].mean()), 3), "p_z_standing": round(float(pz[~air].mean()), 3),
                          "p_z_auc_airborne_vs_standing": auc(pz[air], pz[~air]), "p_z_auc_not_imitated": auc(pz[air & nt], pz[~air & nt]),
                          "p_z_standing_not_imitated": round(float(pz[~air & nt].mean()), 3), "p_z_airborne_not_imitated": round(float(pz[air & nt].mean()), 3),
                          "trunk_centroid_auc_held_out": centroid_auc(hs, air, bd), "trunk_airborne_auc_everywhere_held_out": everywhere}
    return out


def main():
    ap = argparse.ArgumentParser(description="the post top read (telemetry for evaluation only): how stays on the post top start and end, and whether the policy's wish to press Z separates airborne from standing")
    ap.add_argument("run")
    ap.add_argument("--nets", nargs="*", default=[])
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    run = Path(a.run)
    S = states(run)
    rep = {"behaviour": behaviour(run, S)}
    if a.nets:
        rep["policy"] = policy(run, S, a.nets, torch.device(a.device))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
