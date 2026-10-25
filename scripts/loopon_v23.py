import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.archive import Archive
from couch.agent.learn import GAMMA, Value, hudfeat
from couch.agent.ledger import GOAL, LABELS, LIFE_DOWN, RATE, name
from couch.agent.wm import NEUTRAL, Model, padvec
sys.path.insert(1, "/home/yezus/agent/runs/s5/learner/eval")
from common import STORES, telem

DEV = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda:0")
OUT = Path("/home/yezus/agent/runs/s5/loopon")
H, CTX = 20, 150


def load(path):
    st = torch.load(path, map_location="cpu", weights_only=False)
    md = Model(**st["cfg"]).to(DEV).eval()
    md.load_state_dict(st["model"])
    v = Value(**st["vcfg"]).to(DEV).eval()
    v.load_state_dict(st["value"])
    return md, v, st


def labels(run):
    f = Path(LABELS) / name(run.root)
    r = np.fromfile(f.with_suffix(".r.bin"), np.float16).reshape(-1, run.n).astype(np.float32)
    s = np.fromfile(f.with_suffix(".src.bin"), np.uint8).reshape(-1, run.n)
    return r, s


def auc_pairs(score, ret, grp, body, rng, n=200000, B=1000):
    i, j = rng.integers(0, len(score), n), rng.integers(0, len(score), n)
    ok = (grp[i] == grp[j]) & (ret[i] != ret[j])
    i, j = i[ok], j[ok]
    hi = np.where(ret[i] > ret[j], i, j)
    lo = np.where(ret[i] > ret[j], j, i)
    win = (score[hi] > score[lo]).astype(float) + 0.5 * (score[hi] == score[lo])
    if not len(win):
        return {"pairs": 0}
    ub = np.unique(body)
    vals = []
    for _ in range(B):
        pick = set(rng.choice(ub, len(ub)).tolist())
        m = np.array([body[a] in pick and body[b] in pick for a, b in zip(hi, lo)])
        if m.any():
            vals.append(win[m].mean())
    return {"auc": round(float(win.mean()), 4), "ci90": [round(float(np.percentile(vals, 5)), 4), round(float(np.percentile(vals, 95)), 4)], "pairs": int(len(win)), "bodies": int(len(ub))}


@torch.no_grad()
def v2(models, rng):
    A = Archive([str(Path("/home/yezus/agent") / s) for s in STORES])
    states = []
    for si, run in enumerate(A.runs):
        D = telem(si)
        if D is None:
            continue
        r, src = labels(run)
        for b in A.bodies["held"][si]:
            tk = np.asarray(run.v["tick"][:run.R, b])
            for t in range(0, run.R - 610, 20):
                if run.send[t, b] < t + 600 or tk[t] >= D["T"] or tk[t] < 0:
                    continue
                dead = np.flatnonzero((src[t + 1:t + 601, b] & LIFE_DOWN) > 0)
                k = np.arange(1, 601)
                stop = dead[0] + 1 if len(dead) else 600
                g = float(((GAMMA ** (k - 1)) * (r[t + 1:t + 601, b] - RATE["goal"] * ((src[t + 1:t + 601, b] & GOAL) > 0)))[:stop].sum())
                lend = int(run.lend[t, b])
                states.append((si, t, int(b), g, int(D["level"][tk[t], b]), bool(len(dead)), lend))
    S = np.array([x[:4] for x in states], np.float64)
    lvl, died, lend = np.array([x[4] for x in states]), np.array([x[5] for x in states]), np.array([x[6] for x in states])
    sel = rng.permutation(len(S))[:6000]
    S, lvl, died, lend = S[sel], lvl[sel], died[sel], lend[sel]
    tok = lambda si, t, b: np.asarray(A.runs[int(si)].v["tok"][int(t), int(b)])
    cnt = np.stack([np.asarray(A.runs[int(si)].v["count"][int(t), int(b)]) for si, t, b, _ in S])
    own = np.array([min(int(t) + int(rng.integers(50, 500)), int(le)) for (si, t, b, _), le in zip(S, lend)])
    reach = own - 10 > S[:, 1]
    foreign = rng.permutation(len(S))
    for _ in range(5):
        bad = (S[foreign, 0] * 1000 + S[foreign, 2] == S[:, 0] * 1000 + S[:, 2]) | (lvl[foreign] != lvl)
        if not bad.any():
            break
        foreign[bad] = rng.permutation(len(S))[:bad.sum()]
    kind = rng.random(len(S)) < 0.5
    gret = np.where(kind & reach, RATE["goal"] * GAMMA ** np.maximum(own - 10 - S[:, 1] - 1, 0), 0.0)
    out = {}
    for tag, (md, vh, st) in models.items():
        zs, zg = [], []
        for a in range(0, len(S), 256):
            x = torch.as_tensor(np.stack([tok(*S[i, :3]) for i in range(a, min(a + 256, len(S)))])).to(DEV)
            y = torch.as_tensor(np.stack([tok(S[i, 0], own[i], S[i, 2]) if kind[i] else tok(*S[foreign[i], :3]) for i in range(a, min(a + 256, len(S)))])).to(DEV)
            with torch.autocast("cuda", torch.bfloat16):
                zs.append(md.place(md.encode(x[:, None])[:, 0]).float())
                zg.append(md.place(md.encode(y[:, None])[:, 0]).float())
        zs, zg = torch.cat(zs), torch.cat(zg)
        hud = hudfeat(torch.as_tensor(cnt)).to(DEV)
        v0 = vh(zs, torch.zeros_like(zg), torch.zeros(len(zs), dtype=torch.bool, device=DEV), hud).cpu().numpy()
        vg = vh(zs, zg, torch.zeros(len(zs), dtype=torch.bool, device=DEV), hud).cpu().numpy()
        body = (S[:, 0] * 1000 + S[:, 2]).astype(np.int64)
        alive = ~died
        prim = S[:, 3] + gret
        out[tag] = {"primary_ledger_return_with_hindsight_goal_scene_and_survival_matched": auc_pairs(vg[alive], prim[alive], lvl[alive], body[alive], np.random.default_rng(1)),
                    "counter_return_no_goal_scene_and_survival_matched": auc_pairs(v0[alive], S[alive, 3], lvl[alive], body[alive], np.random.default_rng(2)),
                    "counter_return_no_goal_scene_matched_deaths_included": auc_pairs(v0, S[:, 3], lvl, body, np.random.default_rng(3)),
                    "exploratory_pickups_only_vs_zero_survival_matched": auc_pairs(v0[alive & (S[:, 3] >= 0)], S[alive & (S[:, 3] >= 0), 3], lvl[alive & (S[:, 3] >= 0)], body[alive & (S[:, 3] >= 0)], np.random.default_rng(5)),
                    "exploratory_losses_only_vs_zero_deaths_included": auc_pairs(v0[S[:, 3] <= 0], S[S[:, 3] <= 0, 3], lvl[S[:, 3] <= 0], body[S[:, 3] <= 0], np.random.default_rng(6)),
                    "returns": {"positive": int((S[:, 3] > 0).sum()), "negative": int((S[:, 3] < 0).sum()), "negative_alive": int(((S[:, 3] < 0) & alive).sum())}}
        out[tag]["goal_progress_reach_vs_foreign_same_state"] = {"own_goal_mean_v": round(float(vg[kind & reach].mean()), 5), "foreign_goal_mean_v": round(float(vg[~kind].mean()), 5)}
    out["n_states"] = int(len(S))
    out["died_share"] = round(float(died.mean()), 4)
    out["nonzero_counter_return_share"] = round(float((S[:, 3] != 0).mean()), 4)
    return out


@torch.no_grad()
def v3(models, rng, horizons=(25, 100)):
    A = Archive([str(Path("/home/yezus/agent") / s) for s in STORES])
    x = A.xp()
    x = x[(x["row"] >= CTX) & np.array([b % 6 == 5 for b in x["body"]])]
    lab = {}
    rows = []
    for c in x:
        run = A.runs[c["store"]]
        if c["store"] not in lab:
            lab[c["store"]] = labels(run)
        r, src = lab[c["store"]]
        t, b = int(c["row"]), int(c["body"])
        if run.send[t, b] < t + max(horizons) or int(run.lbeg[t, b]) > t - CTX + 1:
            continue
        rows.append((int(c["store"]), t, b) + tuple(float(r[t + 1:t + 1 + h, b].sum()) for h in horizons))
    R = np.array(rows, np.float64)
    out = {"chunks": int(len(R))}
    for j, h in enumerate(horizons):
        out[f"h{h}"] = {"gain": int((R[:, 3 + j] > 0).sum()), "loss": int((R[:, 3 + j] < 0).sum())}
    pick = np.flatnonzero((R[:, 3:] != 0).any(1))
    if not len(pick):
        return out
    R = R[pick]
    for tag, (md, vh, st) in models.items():
        sc, sh = [], []
        perm = rng.permutation(len(R))
        for a in range(0, len(R), 16):
            idx = range(a, min(a + 16, len(R)))
            tk = np.stack([np.asarray(A.runs[int(R[i, 0])].v["tok"][int(R[i, 1]) - CTX + 1:int(R[i, 1]) + 1, int(R[i, 2])]) for i in idx])
            pd = np.stack([np.asarray(A.runs[int(R[i, 0])].v["pad"][int(R[i, 1]) - CTX + 1:int(R[i, 1]) + H + 1, int(R[i, 2])]).astype(np.int64) for i in idx])
            ps = np.stack([np.asarray(A.runs[int(R[perm[i], 0])].v["pad"][int(R[perm[i], 1]) + 1:int(R[perm[i], 1]) + H + 1, int(R[perm[i], 2])]).astype(np.int64) for i in idx])
            cnt = np.stack([np.asarray(A.runs[int(R[i, 0])].v["count"][int(R[i, 1]), int(R[i, 2])]) for i in idx])
            with torch.autocast("cuda", torch.bfloat16):
                z = md.encode(torch.as_tensor(tk).to(DEV)).float()
                ctxa = padvec(torch.as_tensor(pd[:, :CTX]).to(DEV))
                for plan, dst in ((pd[:, CTX:CTX + H], sc), (ps, sh)):
                    zs = md.imagine(z, ctxa, padvec(torch.as_tensor(plan).to(DEV))[:, None])[:, 0].float()
                    zl = zs[:, -1]
                    p = torch.sigmoid(md.event(zl).float())[..., 1]
                    rhat = RATE["stars"] * p[..., 2] + RATE["coins"] * p[..., 1] - RATE["lives"] * torch.maximum(p[..., 0], p[..., 3])
                    v = (GAMMA ** H) * vh(md.place(zl), torch.zeros(len(zl), md.d - md.v, device=DEV), torch.zeros(len(zl), dtype=torch.bool, device=DEV), hudfeat(torch.as_tensor(cnt)).to(DEV))
                    dst.append((rhat + v).cpu().numpy())
        sc, sh = np.concatenate(sc), np.concatenate(sh)
        body = (R[:, 0] * 1000 + R[:, 2]).astype(np.int64)
        res = {}
        for j, h in enumerate(horizons):
            y = R[:, 3 + j]
            m = y != 0
            res[f"h{h}"] = {"executed": auc_pairs(sc[m], np.sign(y[m]), np.zeros(m.sum()), body[m], np.random.default_rng(4), n=20000, B=500),
                            "action_shuffled": auc_pairs(sh[m], np.sign(y[m]), np.zeros(m.sum()), body[m], np.random.default_rng(4), n=20000, B=500)}
        out[tag] = res
    return out


@torch.no_grad()
def conly(models, rng, n=256):
    A = Archive([str(Path("/home/yezus/agent") / s) for s in STORES])
    keys = []
    while len(keys) < n:
        si = int(rng.integers(len(A.runs)))
        run = A.runs[si]
        b = int(rng.choice(A.bodies["held"][si]))
        t = int(rng.integers(CTX, run.R - 1))
        if int(run.lbeg[t, b]) <= t - CTX + 1:
            keys.append((si, t, b))
    out = {}
    for tag, (md, vh, st) in models.items():
        d = {"c_only": [], "stick_only": [], "none": []}
        for a in range(0, n, 32):
            ks = keys[a:a + 32]
            tk = torch.as_tensor(np.stack([np.asarray(A.runs[s].v["tok"][t - CTX + 1:t + 1, b]) for s, t, b in ks])).to(DEV)
            pd = torch.as_tensor(np.stack([np.asarray(A.runs[s].v["pad"][t - CTX + 1:t + 1, b]).astype(np.int64) for s, t, b in ks])).to(DEV)
            cnt = hudfeat(torch.as_tensor(np.stack([np.asarray(A.runs[s].v["count"][t, b]) for s, t, b in ks]))).to(DEV)
            B = len(ks)
            base = torch.tensor(NEUTRAL, device=DEV).repeat(B, H, 1)
            cp = base.clone()
            cp[:, :, 4:8] = torch.randint(0, 2, (B, H, 4), device=DEV)
            sp = base.clone()
            sp[:, :, 0] = torch.randint(0, 25, (B, 1), device=DEV).expand(B, H)
            with torch.autocast("cuda", torch.bfloat16):
                z = md.encode(tk).float()
                score = {}
                for k, plan in (("none", base), ("c_only", cp), ("stick_only", sp)):
                    zl = md.imagine(z, padvec(pd), padvec(plan)[:, None])[:, 0, -1].float()
                    p = torch.sigmoid(md.event(zl).float())[..., 1]
                    rhat = RATE["stars"] * p[..., 2] + RATE["coins"] * p[..., 1] - RATE["lives"] * torch.maximum(p[..., 0], p[..., 3])
                    v = (GAMMA ** H) * vh(md.place(zl), torch.zeros(B, md.d - md.v, device=DEV), torch.zeros(B, dtype=torch.bool, device=DEV), cnt)
                    score[k] = (rhat + v).cpu().numpy()
            d["c_only"] += np.abs(score["c_only"] - score["none"]).tolist()
            d["stick_only"] += np.abs(score["stick_only"] - score["none"]).tolist()
        out[tag] = {"mean_abs_delta_c_only": round(float(np.mean(d["c_only"])), 6), "mean_abs_delta_stick_only": round(float(np.mean(d["stick_only"])), 6),
                    "ratio_c_over_stick": round(float(np.mean(d["c_only"]) / max(np.mean(d["stick_only"]), 1e-12)), 4)}
    return out


def main():
    rng = np.random.default_rng(0)
    models = {"on": load(OUT / "phase_a/on/ckpt.pt"), "shuffled": load(OUT / "phase_a/shuffled/ckpt.pt")}
    res = {"v2": v2(models, rng)}
    print(json.dumps(res["v2"], indent=1), flush=True)
    if len(sys.argv) > 2:
        (OUT / "v2_explore.json").write_text(json.dumps(res, indent=1))
        return
    res["v3"] = v3(models, rng)
    print(json.dumps(res["v3"], indent=1), flush=True)
    res["v4_c_only"] = conly(models, rng)
    print(json.dumps(res["v4_c_only"], indent=1), flush=True)
    (OUT / "v23.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
