import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.far import Place, pooled
import spot_fit
from arrow import telemetry

def auc(pos, neg):
    r = np.argsort(np.argsort(np.r_[pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / max(len(pos) * len(neg), 1))

@torch.no_grad()
def table(D, place, tstat):
    ticks = np.flatnonzero(D["at"] >= 0)
    P = torch.stack([pooled(D["tok"][D["at"][t]], *tstat) for t in ticks])
    E = torch.stack([place(D["tok"][D["at"][t]]).float() for t in ticks])
    return ticks, P, E

def labels(D, ticks, E, span=4, settle=5):
    pad, lit, lid = D["pad"], D["lit"], D["lid"]
    T, n = lid.shape
    still = pad[..., 0] == 12
    K = len(ticks)
    cs = np.cumsum(np.concatenate([np.zeros((1, n)), still.astype(np.int64)]), 0)
    win = lambda a, b: cs[np.clip(b, 0, T)] - cs[np.clip(a, 0, T)]
    t = ticks
    all_still = (win(t - settle, t + 1) == settle + 1)
    none_still = (win(t - 12, t + 13) == 0)
    cos = torch.ones(K, n, device=E.device)
    cos[span:-span] = (E[:-2 * span] * E[2 * span:]).sum(-1)
    same_life = np.ones((K, n), bool)
    same_life[span:-span] = lid[ticks[:-2 * span]] == lid[ticks[2 * span:]]
    moved = none_still & (cos.cpu().numpy() < 0.7) & same_life & lit[ticks]
    return all_still & lit[ticks], moved

def feat(P, k, b, lag=1):
    kk = np.clip(k - lag, 0, None)
    return torch.cat([P[k, b], P[k, b] - P[kk, b]], -1).double()

def main(spot, out_path, train, test, dev="cuda:2"):
    tstat = [v.to(dev) for v in torch.load("/home/yezus/agent/runs/core/senses/token_stats.pt", map_location="cpu", weights_only=False).values()]
    place = Place(*tstat).to(dev).eval(); place.load_state_dict(torch.load(spot, map_location="cpu", weights_only=False)["place"])
    rng = np.random.default_rng(0)
    A, B = [], []
    for r in train:
        D = spot_fit.load(r, dev)
        ticks, P, E = table(D, place, tstat)
        st, mv = labels(D, ticks, E)
        for m, out in ((mv, A), (st, B)):
            k, b = np.nonzero(m)
            s = rng.choice(len(k), min(20000, len(k)), replace=False)
            out.append(feat(P, k[s], b[s]))
        print(json.dumps({"arm": r.split("/")[-1], "frames_called_travelling": int(mv.sum()), "frames_called_standing": int(st.sum()), "of": int(mv.size)}), flush=True)
        del D, P, E
        torch.cuda.empty_cache()
    A, B = torch.cat(A), torch.cat(B)
    mu = (A.mean(0) + B.mean(0)) / 2
    Sw = ((A - A.mean(0)).T @ (A - A.mean(0)) + (B - B.mean(0)).T @ (B - B.mean(0))) / (len(A) + len(B))
    w = torch.linalg.solve(Sw + 0.05 * Sw.diagonal().mean() * torch.eye(len(Sw), dtype=Sw.dtype, device=Sw.device), A.mean(0) - B.mean(0))
    D = spot_fit.load(test, dev)
    ticks, P, E = table(D, place, tstat)
    tel = telemetry(test)
    T = min(len(D["lid"]), len(tel["action"]))
    ok = ticks < T - 3
    ticks = ticks[ok]
    pos = tel["pos"]
    sp = np.linalg.norm(pos[ticks + 3] - pos[ticks], axis=-1)
    fp = (tel["action"][ticks] == 0x0C000227)
    course = (tel["level"][ticks] == 9) & D["lit"][ticks]
    k, b = np.nonzero(course)
    sc = np.zeros(course.shape)
    for i in range(0, len(k), 50000):
        sc[k[i:i + 50000], b[i:i + 50000]] = ((feat(P, k[i:i + 50000], b[i:i + 50000]) - mu) @ w).cpu().numpy()
    trav, stand = course & (sp > 90) & ~fp, course & (sp < 3) & ~fp
    thr = float(np.quantile(sc[stand], 0.95))
    out = {"held_out": test.split("/")[-1], "travelling_vs_standing_auc": round(auc(sc[trav][:20000], sc[stand][:20000]), 4), "travelling_vs_first_person_auc": round(auc(sc[trav][:20000], sc[course & fp][:20000]), 4),
           "first_person_vs_standing_auc": round(auc(sc[course & fp][:20000], sc[stand][:20000]), 4), "share_called_travelling_at_5pct_of_standing": {"travelling": round(float((sc[trav] > thr).mean()), 3), "first_person": round(float((sc[course & fp] > thr).mean()), 3), "slow_walk_3_to_90": round(float((sc[course & (sp >= 3) & (sp <= 90) & ~fp] > thr).mean()), 3)},
           "n": [int(trav.sum()), int(stand.sum()), int((course & fp).sum())]}
    print(json.dumps(out), flush=True)
    torch.save({"w": w.float().cpu(), "mu": mu.float().cpu(), "thr": thr, "read": out, "train": list(train)}, out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:-1], sys.argv[-1])
