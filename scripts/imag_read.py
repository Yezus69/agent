import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import one as drv
from couch.agent.one import CHUNK, GAMMA, TwoHot, pad32, symexp

K = 10


def P(stick=12, A=0, Z=0):
    p = np.zeros(8, np.int64)
    p[0], p[1], p[3] = stick, A, Z
    return p


S_, A_, Z_ = P(), P(A=1), P(Z=1)
FIX = {"still": [S_] * K, "A_Z": [A_, Z_] + [S_] * (K - 2), "A_S_Z": [A_, S_, Z_] + [S_] * (K - 3), "A_A_Z": [A_, A_, Z_] + [S_] * (K - 3), "A_only": [A_] + [S_] * (K - 1),
       "Z_only": [Z_] + [S_] * (K - 1), "walk_up": [P(22)] * K, "walk_down": [P(2)] * K, "walk_left": [P(10)] * K, "walk_right": [P(14)] * K, "jump_fwd": [P(22, A=1)] + [P(22)] * (K - 1)}


def rms(a, b):
    return ((a - b) ** 2).mean(-1).sqrt()


def auc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    if not len(p) or not len(n):
        return None
    r = np.argsort(np.argsort(np.concatenate([p, n]))) + 1.0
    return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


@torch.no_grad()
def read(net, th, z, PR, dev, rng):
    H, pads = torch.as_tensor(z["H"], device=dev), z["pads"].astype(np.int64)
    N, nt = len(H), int(z["n_top"])
    other = rng.permutation(N)
    seqs = {k: np.broadcast_to(np.repeat(np.stack(v), CHUNK, 0), (N, K * CHUNK, 8)) for k, v in FIX.items()}
    real = pads[:, 1:1 + K * CHUNK]
    still_chunk = np.broadcast_to(np.repeat(S_[None], CHUNK, 0), (N, CHUNK, 8))
    nob = real.copy()
    nob[..., 1:] = 0
    seqs |= {"real": real, "other_real": real[other], "real_late1": np.concatenate([still_chunk, real[:, :-CHUNK]], 1),
             "real_early1": np.concatenate([pads[:, 1 + CHUNK:1 + K * CHUNK], still_chunk], 1), "real_nobuttons": nob}
    probe = {k: (torch.as_tensor(PR[k + "_W"], dtype=torch.float32, device=dev), float(PR[k + "_b"])) for k in ("air", "gp_any")}
    out = {}
    for name, tk in seqs.items():
        tk = torch.as_tensor(np.ascontiguousarray(tk), device=dev)
        hh = H[:, 0].clone()
        h2 = hh.clone()
        rec = {"h": [], "h2": [], "air": [], "gp": [], "sc1": 0, "sc2": 0}
        d1 = d2 = torch.zeros(N, device=dev)
        disc = 1.0
        for j in range(K):
            ach = torch.stack([pad32(tk[:, j * CHUNK + i]) for i in range(CHUNK)], 1).float()
            hh, h2 = net.dyn(hh, ach), net.dyn2(h2, ach)
            rec["h"].append(hh)
            rec["h2"].append(h2)
            rec["air"].append(hh.float() @ probe["air"][0] + probe["air"][1])
            rec["gp"].append(hh.float() @ probe["gp_any"][0] + probe["gp_any"][1])
            for q, x in ((1, hh), (2, h2)):
                d = torch.sigmoid(net.dead(x).float()[:, 0])
                if q == 1:
                    d1 = torch.maximum(d1, d)
                    rec["sc1"] = rec["sc1"] + disc * (1 - d1) * (th.mean(net.rew(x)).float() - 0.1 * symexp(net.pain(x).float()[:, 0]).clamp(min=0))
                else:
                    d2 = torch.maximum(d2, d)
                    rec["sc2"] = rec["sc2"] + disc * (1 - d2) * (th.mean(net.rew(x)).float() - 0.1 * symexp(net.pain(x).float()[:, 0]).clamp(min=0))
            disc *= GAMMA ** CHUNK
        rec["sc1"] = rec["sc1"] + disc * ((1 - d1) * net.values(hh, th).float().mean(-1) - d1)
        rec["sc2"] = rec["sc2"] + disc * ((1 - d2) * net.values(h2, th).float().mean(-1) - d2)
        out[name] = rec
    return out, nt


def summary(R, z, nt, H, sel):
    s = {}
    real_h = lambda k: H[:, CHUNK * k]
    alts = [n for n in R if n != "real"]
    for k in (1, 2, 3, 5, 10):
        e = {n: rms(R[n]["h"][k - 1], real_h(k)).cpu().numpy()[sel] for n in R}
        closer = np.stack([e[n] < e["real"] for n in alts], 1)
        s[f"k{k}"] = {"real_is_best": round(float((~closer).all(1).mean()), 3), "alts_closer": round(float(closer.mean()), 3), "err_real": round(float(e["real"].mean()), 4),
                      "err_still": round(float(e["still"].mean()), 4), "copy_err": round(float(rms(H[:, 0], real_h(k)).cpu().numpy()[sel].mean()), 4),
                      "div_AZ_over_err": round(float((rms(R["A_Z"]["h"][k - 1], R["still"]["h"][k - 1]).cpu().numpy()[sel] / e["real"]).mean()), 4)}
    air, gp = z["lab_air"], z["lab_gp"]
    for k in (1, 2, 3, 5):
        t_air = air[sel, CHUNK * k].astype(bool)
        im = R["real"]["air"][k - 1].cpu().numpy()[sel]
        st = R["still"]["air"][k - 1].cpu().numpy()[sel]
        s[f"k{k}"] |= {"air_rate": round(float(t_air.mean()), 3), "auc_air_imag_real_pads": auc(im[t_air], im[~t_air]), "auc_air_imag_still_pads": auc(st[t_air], st[~t_air])}
        g = gp[sel, CHUNK * (k - 1) + 1:CHUNK * k + 1].any(1)
        img = R["real"]["gp"][k - 1].cpu().numpy()[sel]
        s[f"k{k}"] |= {"gp_rate": round(float(g.mean()), 3), "auc_gp_imag_real_pads": auc(img[g], img[~g])}
    sc = lambda n: torch.minimum(R[n]["sc1"], R[n]["sc2"]).cpu().numpy()[sel]
    s["score_minus_still"] = {n: round(float((sc(n) - sc("still")).mean()), 4) for n in ("A_Z", "A_only", "Z_only", "jump_fwd", "real")}
    s["air_gap_Aonly_minus_still_k1_k2"] = [round(float((R["A_only"]["air"][k] - R["still"]["air"][k]).cpu().numpy()[sel].mean()), 3) for k in (0, 1)]
    s["gp_gap_AZ_minus_still_k2_k4"] = [round(float((R["A_Z"]["gp"][k] - R["still"]["gp"][k]).cpu().numpy()[sel].mean()), 3) for k in (1, 3)]
    return s


def main():
    ap = argparse.ArgumentParser(description="how faithfully a network's imagination follows its presses, on held-out moments collected by runs/lab/deep-2026-11-06 (evaluation only)")
    ap.add_argument("--nets", nargs="+", required=True)
    ap.add_argument("--cols", default="/home/yezus/agent/runs/lab/deep-2026-11-06/worldmodel")
    ap.add_argument("--tags", nargs="+", default=["O18-dense", "O16-1", "O16-2"])
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    th = TwoHot().to(dev)
    PR = np.load(Path(a.cols) / "probes.npz")
    res = {}
    for p in a.nets:
        net, _ = drv.load_net(p, dev)
        allR, Z, Hs, tops = [], [], [], []
        for tag in a.tags:
            z = np.load(Path(a.cols) / f"col_{tag}.npz")
            R, nt = read(net, th, z, PR, dev, np.random.default_rng(3))
            allR.append(R)
            Z.append(z)
            Hs.append(torch.as_tensor(z["H"], device=dev))
            tops.append(np.arange(len(z["H"])) < nt)
        cat = {n: {k: [torch.cat([R[n][k][j] for R in allR]) for j in range(K)] if k in ("h", "h2", "air", "gp") else torch.cat([R[n][k] for R in allR]) for k in allR[0][n]} for n in allR[0]}
        zc = {k: np.concatenate([z[k] for z in Z]) for k in ("lab_air", "lab_gp")}
        H = torch.cat(Hs)
        top = np.concatenate(tops)
        res[p] = {"post_top": summary(cat, zc, None, H, top) | {"states": int(top.sum())}, "travel": summary(cat, zc, None, H, ~top) | {"states": int((~top).sum())}}
        print(json.dumps({p: res[p]["post_top"]["k1"] | {"score": res[p]["post_top"]["score_minus_still"]}}), flush=True)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
