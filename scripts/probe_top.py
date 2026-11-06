import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import one as drv
from couch.agent.one import NMEM, TwoHot, move_name, move_prior, q_index, state
from ladder import POST
from landings import telemetry

W, AIR = 256, 0x800


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", required=True)
    ap.add_argument("--run", default="/home/yezus/agent/runs/lab/O18-dense/20261106-042245/learn")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--q-go", type=float, default=0.19)
    ap.add_argument("--adv-min", type=float, default=0.15)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    dev, run = torch.device(a.device), Path(a.run)
    path = str(run / "learner_replay.npz")
    z = np.load(path)
    x, mem = drv.npz_memmap(path, "x"), drv.npz_memmap(path, "mem") if "mem" in z.files else None
    c, n = x.shape[:2]
    t, off = int(z["t"]), int(json.load(open(run / "meta.json"))["off"])
    A, sc, f, lit = (np.asarray(z[k]) for k in ("a", "sc", "f", "lit"))
    D = telemetry(run)
    rows = np.arange(max(0, t - c, off) + W, t)
    s = rows - off - 1
    rows, s = rows[(s >= 0) & (s < len(D["level"]))], s[(s >= 0) & (s < len(D["level"]))]
    lv, pos, act = D["level"][s], D["pos"][s], D["action"][s].astype(np.int64)
    dp = np.where(lv == 9, np.hypot(pos[..., 0] - POST[0], pos[..., 2] - POST[1]), np.inf)
    air, y, ok = (act & AIR) > 0, pos[..., 1], lit[rows % c]
    cls = {"on_top": ok & (dp < 48) & ~air & (y > 800), "beside": ok & (dp >= 60) & (dp < 200) & ~air & (y < 800), "far": ok & (lv == 9) & (dp >= 2000) & ~air}
    rng = np.random.default_rng(a.seed)
    probe = {}
    for k, m in cls.items():
        r_, b_ = np.nonzero(m)
        sel = rng.choice(len(r_), size=min(len(r_), a.n), replace=False) if k != "on_top" else np.arange(len(r_))
        probe[k] = (rows[r_[sel]], b_[sel])
    th = TwoHot().to(dev)
    out = {"run": str(run), "classes": {k: int(len(v[0])) for k, v in probe.items()}, "nets": {}}
    for p in a.nets:
        net, _ = drv.load_net(p, dev)
        res = {}
        for k, (d, b) in probe.items():
            H = []
            for j in range(0, len(d), 32):
                dj, bj = d[j:j + 32], b[j:j + 32]
                win = (dj[:, None] - W + 1 + np.arange(W)[None]) % c
                bt = {kk: torch.as_tensor(np.ascontiguousarray(arr[win, bj[:, None]])).to(dev) for kk, arr in (("x", x), ("a", A), ("sc", sc), ("f", f))}
                bt["mem"] = (torch.as_tensor(np.ascontiguousarray(mem[win[:, 0], bj])).to(dev)[:, None] if mem is not None else torch.zeros(len(dj), 1, NMEM, device=dev))
                with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16):
                    H.append(state(net, bt, W)[:, -1].float())
            H = torch.cat(H)
            with torch.no_grad():
                prog = net.prog(H).float()[:, 0].cpu().numpy()
                val = net.values(H, th).float().mean(-1).cpu().numpy()
                qa = net.q(H).float().cpu().numpy()
                ap_ = net.adv(H).float().softmax(-1).cpu().numpy()
            best, fire = [], 0
            for i in range(len(H)):
                voc = move_prior([int(cc) for cc in np.argsort(-ap_[i])[:4] if cc and ap_[i, cc] >= a.adv_min])
                qs = {cc: float(qa[i, q_index(cc)]) for cc in voc}
                top = max(qs, key=qs.get)
                best.append(move_name(top))
                fire += qs[top] > a.q_go
            names, counts = np.unique(best, return_counts=True)
            res[k] = {"progress": round(float(prog.mean()), 3), "value": round(float(val.mean()), 3), "trigger_rate": round(fire / len(H), 3),
                      "best_move": {str(nm): int(cn) for nm, cn in sorted(zip(names, counts), key=lambda u: -u[1])[:4]}, "_prog": prog}
        pt, pb = res["on_top"].pop("_prog"), res["beside"].pop("_prog")
        res["far"].pop("_prog")
        res["auc_progress_top_vs_beside"] = round(float((pt[:, None] > pb[None]).mean() + 0.5 * (pt[:, None] == pb[None]).mean()), 3)
        res["value_top_minus_beside"] = round(res["on_top"]["value"] - res["beside"]["value"], 3)
        out["nets"][p] = res
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
