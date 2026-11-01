import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aim_closure import keyframes, mutual, positions, seq_score, token_desc, topk_other
from aim_fit import POST, from_old, spearman, telemetry


def graph(seg, row, stride, ci, cj, w_close):
    nxt = np.flatnonzero((seg[:-1] == seg[1:]) & (row[1:] - row[:-1] == stride))
    src = np.concatenate([nxt, ci, cj])
    dst = np.concatenate([nxt + 1, cj, ci])
    w = np.concatenate([np.full(len(nxt), float(stride)), np.full(2 * len(ci), w_close)])
    return len(seg), src, dst, w


@torch.no_grad()
def time_to(G, targets, limit, dev):
    n, src, dst, w = G
    s, d, wt = (torch.as_tensor(v, device=dev) for v in (src, dst, w.astype(np.float32)))
    tt = torch.full((len(targets), n), float("inf"), device=dev)
    tt[torch.arange(len(targets), device=dev), torch.as_tensor(targets, device=dev)] = 0.0
    for _ in range(int(limit) + 1):
        new = tt.scatter_reduce(1, s[None].expand(len(targets), -1), wt[None] + tt[:, d], reduce="amin")
        if torch.equal(new, tt):
            break
        tt = new
    tt[tt > limit] = float("inf")
    return tt.cpu().numpy()


@torch.no_grad()
def locate(D, seg, row, q, cand, stride, k=8, bs=2048):
    Dc = D[torch.as_tensor(cand, device=D.device)]
    best_j, best_s = np.full(len(q), -1), np.full(len(q), -1.0, np.float32)
    for s in range(0, len(q), bs):
        S = (D[torch.as_tensor(q[s:s + bs], device=D.device)] @ Dc.T).float()
        _, ix = S.topk(k, dim=1)
        ix = cand[ix.cpu().numpy()]
        qi = np.repeat(q[s:s + bs], k)
        sc = seq_score(D, seg, row, qi, ix.ravel(), stride).reshape(-1, k)
        a = sc.argmax(1)
        best_j[s:s + bs] = ix[np.arange(len(a)), a]
        best_s[s:s + bs] = sc[np.arange(len(a)), a]
    return best_j, best_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--held", default="24,25,26,27,28,29,30,31")
    ap.add_argument("--tau", type=float, default=0.9)
    ap.add_argument("--w-close", type=float, default=1.0)
    ap.add_argument("--limit", type=float, default=1500.0)
    ap.add_argument("--targets", type=int, default=40)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "map.jsonl", "a")
    log = lambda s: (print(s, flush=True), logf.write(s + "\n"), logf.flush())
    dev = torch.device(a.device)
    runs = a.runs.split(",")
    rings = [from_old(r, log) for r in runs]
    tels = [telemetry(r) for r in runs]
    held = np.array([int(h) for h in a.held.split(",")])
    parts = []
    for k, (ring, off) in enumerate(rings):
        r, b = keyframes(ring, a.stride)
        parts.append((np.full(len(r), k), r, b, (k * 64 + b) * 10 ** 7 + ring.seg[r % ring.c, b]))
    run, row, body, seg = (np.concatenate([p[j] for p in parts]) for j in range(4))
    D = torch.cat([token_desc(rings[k][0], row[run == k], body[run == k], 0, dev) for k in range(len(rings))])
    lv, P = positions(rings, tels, run, row, body)
    is_held = np.isin(body, held)
    train = np.flatnonzero(~is_held)
    t0 = time.time()
    Dt = D[torch.as_tensor(train, device=dev)]
    vals, idx = topk_other(Dt, seg[train], row[train], 8, 100)
    mi, mj = mutual(idx)
    sc = seq_score(D, seg, row, train[mi], train[mj], a.stride)
    keep = sc >= a.tau
    ci, cj = train[mi[keep]], train[mj[keep]]
    dm = np.linalg.norm(P[ci] - P[cj], axis=1)
    log(json.dumps({"train_keyframes": int(len(train)), "matches": int(keep.sum()), "match_p300": round(float((dm < 300).mean()), 3), "match_med": round(float(np.median(dm)), 1), "build_s": round(time.time() - t0, 1)}))
    G = graph(seg, row, a.stride, ci, cj, a.w_close)
    q = np.flatnonzero(is_held & (lv == 9))
    bj, bs_ = locate(D, seg, row, q, train, a.stride)
    ok = bs_ >= a.tau
    dl = np.linalg.norm(P[q] - P[bj], axis=1)
    sameb = lv[bj] == 9
    loc = {"held_course_keyframes": int(len(q)), "located": round(float(ok.mean()), 3), "loc_med": round(float(np.median(dl[ok & sameb])), 1), "loc_p150": round(float((dl[ok & sameb] < 150).mean()), 3), "loc_p300": round(float((dl[ok & sameb] < 300).mean()), 3), "loc_wrong_scene": round(float((~sameb[ok]).mean()), 4)}
    log(json.dumps({"locate": loc}))
    rng = np.random.default_rng(0)
    tr_course = train[lv[train] == 9]
    dpost = np.hypot(P[tr_course, 0] - POST[0], P[tr_course, 2] - POST[1])
    sets = {"post": rng.choice(tr_course[dpost < 300], a.targets, replace=False), "course": rng.choice(tr_course, a.targets, replace=False)}
    nxt = np.searchsorted(q, q + 4)
    pair = (nxt < len(q)) & (q + 4 < len(seg))
    pair[pair] &= (seg[np.minimum(q[pair] + 4, len(seg) - 1)] == seg[q[pair]]) & (row[np.minimum(q[pair] + 4, len(seg) - 1)] == row[q[pair]] + 4 * a.stride)
    for name, tg in sets.items():
        tt = time_to(G, tg, a.limit, dev)
        est = np.where(ok, tt[:, bj], np.inf)
        true = np.linalg.norm(P[q][None] - P[tg][:, None], axis=-1)
        fin = np.isfinite(est) & (true < 3000)
        res = {"targets": int(len(tg)), "reach_share": round(float(np.isfinite(est).mean()), 3)}
        rho = [spearman(est[j, fin[j]], true[j, fin[j]]) for j in range(len(tg)) if fin[j].sum() > 30]
        res["dist_spearman_med"] = round(float(np.median(rho)), 3) if rho else None
        for th in (3, 6, 15, 30):
            fire = est <= th
            res[f"fire{th}"] = {"n": int(fire.sum()), "p150": round(float((true[fire] < 150).mean()), 3) if fire.any() else None, "p300": round(float((true[fire] < 300).mean()), 3) if fire.any() else None,
                                "med": round(float(np.median(true[fire])), 1) if fire.any() else None, "recall150": round(float((fire & (true < 150)).sum() / max(1, (true < 150).sum())), 3)}
        qi = np.flatnonzero(pair)
        qn = np.searchsorted(q, q[qi] + 4)
        good = qn < len(q)
        qi, qn = qi[good], qn[good]
        mv = np.linalg.norm(P[q[qn]] - P[q[qi]], axis=1) > 60
        ch_est = est[:, qn] - est[:, qi]
        ch_true = true[:, qn] - true[:, qi]
        both = np.isfinite(ch_est) & mv[None] & (true[:, qi] < 3000)
        rho_s = [spearman(ch_est[j, both[j]], ch_true[j, both[j]]) for j in range(len(tg)) if both[j].sum() > 30]
        res["steer_spearman_med"] = round(float(np.median(rho_s)), 3) if rho_s else None
        res["steer_pairs_med"] = int(np.median(both.sum(1)))
        log(json.dumps({"set": name, "tau": a.tau} | res))


if __name__ == "__main__":
    main()
