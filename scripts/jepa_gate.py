import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

from couch.agent.archive import Archive, stores
from couch.agent.learn import Learner
from couch.agent.policy import Pad
from couch.agent.wm import CAMSCALE, EV, HOR, SLOW, Feed, padvec

HORIZONS, HIST, N, BOOT, NEAR = (10, 20, 50), 150, 1000, 1000, 10
L = HIST + max(HORIZONS)
EVAL = Path("/home/yezus/agent/runs/s5/learner/eval")


def telemetry(run):
    fs = sorted(glob.glob(str(run / "telem" / "t*.npz")))
    if not fs or Path(fs[0]).stem != "t00000000":
        return None
    return np.concatenate([np.load(f)["level"] for f in fs]), np.concatenate([np.load(f)["pos"] for f in fs])


def xp_items(ar, rng):
    x, out = ar.xp(), []
    for si, run in enumerate(ar.runs):
        tel = telemetry(run.root.parent)
        c = x[(x["store"] == si) & (x["row"] >= HIST - 1) & np.isin(x["body"], ar.bodies["held"][si])]
        if tel is None or not len(c):
            continue
        lv, pos = tel
        t0 = c["row"] - HIST + 1
        ok = (t0 + L <= run.R) & (c["tick"] < len(lv))
        ok[ok] &= run.send[t0[ok], c["body"][ok]] >= t0[ok] + L - 1
        c = c[ok]
        LV, PS = lv[c["tick"], c["body"]], pos[c["tick"], c["body"]]
        for i in range(len(c)):
            same = np.flatnonzero((LV == LV[i]) & ~((c["body"] == c["body"][i]) & (np.abs(c["row"] - c["row"][i]) < 50)))
            if len(same):
                j = same[int(rng.choice(np.argsort(np.linalg.norm(PS[same] - PS[i], axis=-1))[:NEAR]))]
                out.append((si, int(c["row"][i]) - HIST + 1, int(c["body"][i]), int(c["len"][i]), int(c["row"][j]) - HIST + 1, int(c["body"][j])))
    return [out[i] for i in rng.permutation(len(out))]


@torch.no_grad()
def embed(model, feed, key, dev, n=L):
    cols = {}
    for i in range(0, len(key), 16):
        x = feed.read(key[i:i + 16], n)
        with torch.autocast("cuda", torch.bfloat16):
            x["z"] = model.encode(x["tokens"].to(dev)).float().cpu()
        x.pop("tokens")
        for k, v in x.items():
            cols.setdefault(k, []).append(v)
    return {k: torch.cat(v) for k, v in cols.items()}


@torch.no_grad()
def predict(model, z, p, h, dev):
    out = []
    for i in range(0, len(z), 64):
        zz, pp = z[i:i + 64].to(dev), p[i:i + 64].to(dev)
        a = padvec(pp[:, :HIST - 1 + h])
        with torch.autocast("cuda", torch.bfloat16):
            out.append(model.rollout(zz[:, :HIST], a[:, :HIST], a[:, HIST - 1:HIST - 1 + h])[:, -1].float().cpu())
    return torch.cat(out)


def boot(groups, fn, rng, n=BOOT):
    g = np.asarray(groups)
    idx = {x: np.flatnonzero(g == x) for x in np.unique(g)}
    u = list(idx)
    v = [fn(np.concatenate([idx[u[j]] for j in rng.integers(len(u), size=len(u))])) for _ in range(n)]
    return [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]


BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")


def rank_auc(x, y):
    if y.min() == y.max():
        return float("nan")
    r = np.argsort(np.argsort(x, kind="stable"), kind="stable") + 1.0
    n1 = y.sum()
    return float((r[y > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def auc(e, s):
    return float(((e < s) + 0.5 * (e == s)).mean())


def auprc(p, y):
    if y.sum() == 0:
        return float("nan")
    o = np.argsort(-p, kind="stable")
    tp = np.cumsum(y[o])
    return float((tp / np.arange(1, len(y) + 1))[y[o] > 0].sum() / y.sum())


TYPES = {"coin_rise": "coins", "terminal": "term"}
UNMEASURED = ("lives_drop", "star_rise", "health_drop_reader", "band_drop")


def loadj(name):
    return json.load(open(EVAL / name))


def keyof(ar, store, row, body):
    return ar.where[str((Path("/home/yezus/agent") / store).resolve())], int(row), int(body)


def valid(ar, s, t, b, n):
    run = ar.runs[s]
    return 0 <= t and t + n <= run.R and run.send[t, b] >= t + n - 1


@torch.no_grad()
def anchor_scores(model, feed, keys, dev):
    out = {"model": [], "state_only": [], "shuffled_pads": []}
    for i in range(0, len(keys), 32):
        x = feed.read(keys[i:i + 32], HIST)
        zz, pp = None, x["pad"].to(dev)
        with torch.autocast("cuda", torch.bfloat16):
            zz = model.encode(x["tokens"].to(dev))
            sh = pp.roll(1, 0)
            for nm, v in (("model", model.predict(zz, padvec(pp))[:, -1]), ("shuffled_pads", model.predict(zz, padvec(sh))[:, -1])):
                out[nm].append(torch.sigmoid(model.event(v.float()).float()).cpu())
            out["state_only"].append(torch.sigmoid(model.event(zz[:, -1].float(), True).float()).cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def score_events(model, feed, ar, dev, rng, nneg):
    ev = [e for e in loadj("events.json")["events"] if e["type"] in TYPES]
    by = {}
    for e in ev:
        by.setdefault((e["type"], e["store"], e["body"]), []).append(e["row"])
    pos, meta = [], []
    for T in TYPES:
        ind = [e for e in ev if e["type"] == T and e["independent"] and (e["stable"] or T == "terminal")]
        for k in HOR:
            for e in ind:
                s, r, b = keyof(ar, e["store"], e["row"], e["body"])
                t = r - int(rng.integers(1, k + 1))
                if valid(ar, s, t - HIST + 1, b, HIST + k):
                    pos.append((s, t - HIST + 1, b))
                    meta.append((T, k, 1, f"{e['store']}#{b}"))
    neg = feed.keys(nneg, HIST + max(HOR) + 10, "held", np.zeros(nneg, bool))
    keys = np.array(pos + [tuple(x) for x in neg], np.int64)
    perm = rng.permutation(len(keys))
    sc = {k: v[torch.from_numpy(np.argsort(perm))] for k, v in anchor_scores(model, feed, keys[perm], dev).items()}
    nP, out = len(pos), {"unmeasured_types": list(UNMEASURED), "positives": "stable independent coin rises; independent terminal transitions", "negatives_pool": int(nneg), "rule": "positive anchor t = event row - U{1..k} (event in (t, t+k]); negatives: Archive held windows with no event of that type within [t-100, t+k+10]; scores at t from 150 ticks of history and the pad executed at t"}
    for T, ch in TYPES.items():
        j = EV.index(ch)
        for q, k in enumerate(HOR):
            pi = [i for i, m in enumerate(meta) if m[0] == T and m[1] == k]
            ni = []
            for i, (s, t0, b) in enumerate(neg):
                t = t0 + HIST - 1
                rows = by.get((T, str(ar.runs[s].root).split("/agent/")[-1], int(b)), [])
                if not any(t - 100 <= r <= t + k + 10 for r in rows):
                    ni.append(nP + i)
            r = {"independent_events": len(pi), "negatives": len(ni)}
            if len(pi) < 20:
                r["status"] = "unmeasured"
                out[f"{T}@{k}"] = r
                continue
            if len(pi) < 50:
                r["status"] = "under the 50-event bar: reported, not a gate result"
            idx = np.array(pi + ni)
            y = np.r_[np.ones(len(pi)), np.zeros(len(ni))]
            g = np.array([meta[i][3] for i in pi] + [f"{ar.runs[neg[i - nP][0]].root.parent.name}#{neg[i - nP][2]}" for i in ni])
            P = {nm: v[idx, j, q].numpy() for nm, v in sc.items()}
            r["prevalence"] = round(float(y.mean()), 4)
            for nm, v in P.items():
                r[f"auprc_{nm}"] = round(auprc(v, y), 4)
            r["gain_vs_state_ci95"] = boot(g, lambda i: auprc(P["model"][i], y[i]) - auprc(P["state_only"][i], y[i]), rng, 300)
            r["gain_vs_shuffled_ci95"] = boot(g, lambda i: auprc(P["model"][i], y[i]) - auprc(P["shuffled_pads"][i], y[i]), rng, 300)
            r["pass"] = bool(r["auprc_model"] >= 2 * r["prevalence"] and r["gain_vs_state_ci95"][0] > 0 and r["gain_vs_shuffled_ci95"][0] > 0)
            out[f"{T}@{k}"] = r
    return out


@torch.no_grad()
def frames(model, feed, keys, dev):
    z = []
    for i in range(0, len(keys), 256):
        x = feed.read(keys[i:i + 256], 1)
        with torch.autocast("cuda", torch.bfloat16):
            z.append(model.encode(x["tokens"][:, 0].to(dev)).float().cpu())
    return torch.cat(z)


def shift(ar, keys, o):
    out = keys.copy()
    for i, (s, r, b) in enumerate(keys):
        run = ar.runs[s]
        out[i, 1] = min(max(r + o, int(run.lbeg[r, b])), int(run.send[r, b]), run.R - 1)
    return out


@torch.no_grad()
def slowat(model, feed, keys, dev):
    k = keys.copy()
    k[:, 1] = np.maximum(k[:, 1] - SLOW + 1, 0)
    out = []
    for i in range(0, len(k), 64):
        x = feed.read(k[i:i + 64], SLOW)
        with torch.autocast("cuda", torch.bfloat16):
            out.append(model.slowstate(model.encode(x["tokens"].to(dev)), x["pad"].to(dev)).float()[:, 0].cpu())
    return torch.cat(out)


@torch.no_grad()
def slowroll(model, z, pad, dev):
    out = []
    for i in range(0, len(z), 64):
        zz, pp = z[i:i + 64].to(dev), pad[i:i + 64].to(dev)
        with torch.autocast("cuda", torch.bfloat16):
            s = model.slowstate(zz[:, HIST - SLOW:HIST + 2 * SLOW], pp[:, HIST - SLOW:HIST + 2 * SLOW]).float()
            pv = padvec(pp[:, HIST:HIST + 2 * SLOW]).unflatten(1, (2, SLOW))
            s2 = model.slow.step(model.slow.step(s[:, 0], pv[:, 0]), pv[:, 1]).float()
        out.append(torch.stack([s2, s[:, 2]], 1).cpu())
    return torch.cat(out)


def score_relation(model, feed, ar, dev, rng, hitp):
    rp = loadj("relation_pairs.json")
    P, Nn = rp["positives"], rp["negatives"]
    ka = np.array([keyof(ar, p["a"]["store"], p["a"]["row"], p["a"]["body"]) for p in P], np.int64)
    kp = np.array([keyof(ar, p["b"]["store"], p["b"]["row"], p["b"]["body"]) for p in P], np.int64)
    kn = np.array([keyof(ar, p["b"]["store"], p["b"]["row"], p["b"]["body"]) for p in Nn], np.int64)
    za, zp, zn = frames(model, feed, ka, dev), frames(model, feed, kp, dev), frames(model, feed, kn, dev)
    g = np.array([f"{p['a']['store']}#{p['a']['body']}" for p in P])
    out = {"triplets": len(P)}
    for nm, f in (("place", model.place), ("full", lambda z: z), ("view_block", lambda z: z[..., :model.v])):
        dp, dn = (f(za) - f(zp)).pow(2).mean(-1).numpy(), (f(za) - f(zn)).pow(2).mean(-1).numpy()
        w = lambda i: float((dp[i] < dn[i]).mean())
        out[nm] = {"win": round(w(np.arange(len(dp))), 4), "ci95": boot(g, w, rng)}
    out["pass_80"] = bool(out["place"]["win"] >= 0.80)
    same = np.array([n["eval"]["level_a"] == n["eval"]["level_b"] for n in Nn])
    dp, dn = (model.place(za) - model.place(zp)).pow(2).mean(-1).numpy(), (model.place(za) - model.place(zn)).pow(2).mean(-1).numpy()
    w = lambda i: float((dp[i] < dn[i]).mean())
    out["within_scene_place"] = {"n": int(same.sum()), "win_ties_fail": round(w(np.flatnonzero(same)), 4), "ci95": boot(g[same], lambda i: float((dp[same][i] < dn[same][i]).mean()), rng), "pass_80": bool(w(np.flatnonzero(same)) >= 0.80)}
    if model.slow is not None:
        sa, sp, sn = slowat(model, feed, ka, dev), slowat(model, feed, kp, dev), slowat(model, feed, kn, dev)
        dp, dn = (sa - sp).pow(2).mean(-1).numpy(), (sa - sn).pow(2).mean(-1).numpy()
        out["slow_state"] = {"win": round(float((dp < dn).mean()), 4), "within_scene_win_ties_fail": round(float((dp[same] < dn[same]).mean()), 4), "ci95": boot(g, lambda i: float((dp[i] < dn[i]).mean()), rng)}
    mo = lambda k: model.moment(torch.stack([frames(model, feed, shift(ar, k, o), dev) for o in (-20, -10, 0, 10, 20)], 1))
    ma, mp, mn = mo(ka), mo(kp), mo(kn)
    dp, dn = (ma - mp).pow(2).mean(-1).numpy(), (ma - mn).pow(2).mean(-1).numpy()
    w = lambda i: float((dp[i] < dn[i]).mean())
    out["moment_place"] = {"win": round(w(np.arange(len(dp))), 4), "ci95": boot(g, w, rng), "note": "each end pooled over its own +-10/+-20 neighbours (the goal-as-moment encoding); diagnostic, the frozen bar is on single frames"}
    co = loadj("camera_only.json")
    ch = [c for c in co["chunks"] + co["pad_stream"] if (c.get("eval") or {}).get("dyaw", 0) >= 20]
    out["camera_only_n"] = len(ch)
    if not ch:
        out["camera_only"] = "unmeasured: the archive has no camera-only chunk with >= 20 deg of view change (camera_only.json)"
    if ch and hitp:
        ks = np.array([keyof(ar, c["store"], c["start_row"], c["body"]) for c in ch], np.int64)
        ke = np.array([keyof(ar, c["store"], c["end_row"], c["body"]) for c in ch], np.int64)
        zs, ze = model.place(frames(model, feed, ks, dev)), model.place(frames(model, feed, ke, dev))
        goals = model.place(zn)
        hit = lambda z: torch.sigmoid(hitp["a"] * (z[:, None] - goals[None]).pow(2).mean(-1) + hitp["b"]) >= hitp["level"]
        new = hit(ze) & ~hit(zs)
        out["camera_only_false_arrival_rate"] = round(float(new.float().mean()), 5)
        out["camera_only_self_arrival"] = round(float((torch.sigmoid(hitp["a"] * (ze - zs).pow(2).mean(-1) + hitp["b"]) >= hitp["level"]).float().mean()), 4)
        out["camera_only_pass_5pct"] = bool(out["camera_only_false_arrival_rate"] <= 0.05)
        out["camera_only_note"] = "false arrival = a look-alike wrong-place goal (the 2,000 negatives) judged reached at the chunk end but not at its start; n chunks is small"
    return out


@torch.no_grad()
def agreement(lr, w, dev, n=256):
    z, pad = w["z"][:n].to(dev), w["pad"][:n].to(dev)
    b = torch.arange(len(z), device=dev)
    h = torch.tensor(lr.horizons, device=dev)[b % len(lr.horizons)]
    t = torch.full_like(b, HIST - 1)
    with lr.amp():
        zt, g, best = (torch.cat(x) for x in zip(*(lr.targets(z, pad, b[i:i + 32], t[i:i + 32], h[i:i + 32]) for i in range(0, len(b), 32))))
        mode = Pad(lr.policy(zt, g, h)[:, 0]).mode()
    lp = pad[b, t]
    prior = Pad(probs=lr.prior.expand(len(b), -1)).mode()
    f = lambda x, y: round(float((x == y).float().mean()), 4)
    return {"states": len(b), "horizons": list(lr.horizons), "plan": list(lr.plan), "policy_vs_planner_stick": f(mode[:, 0], best[:, 0]), "policy_vs_planner_btn": f(mode[:, 1:], best[:, 1:]),
            "prior_mode_vs_planner_stick": f(prior[:, 0], best[:, 0]), "prior_mode_vs_planner_btn": f(prior[:, 1:], best[:, 1:]), "logged_vs_planner_stick": f(lp[:, 0], best[:, 0]), "policy_vs_logged_stick": f(mode[:, 0], lp[:, 0])}


GOALS = Path("/home/yezus/agent/runs/s5/goals")
PROBE_CEILING_U = 41


def centre(pr):
    if "center_xz" in pr:
        return np.array(pr["center_xz"], np.float64)
    if "box_xz" in pr:
        return np.mean(pr["box_xz"], 0)
    if "segment_xz" in pr:
        return np.mean(pr["segment_xz"], 0)
    return None


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def score_steer(model, feed, ar, dev, rng, n=3000, near=3000.0):
    tel = {si: telemetry(run.root.parent) for si, run in enumerate(ar.runs)}
    out = {"rule": "held-out bodies, frames of the goal's level within 3,000 u of its centre (telemetry, evaluation only): Spearman between the non-viewpoint latent distance to the goal (mean of its exemplars' +-10/+-20 moments) and the telemetry distance to the goal centre; positive = the latent distance falls as the body nears the goal"}
    for f in sorted(GOALS.glob("*.json")):
        g = json.loads(f.read_text())
        if not isinstance(g, dict):
            continue
        pr = g.get("predicate") or {}
        c = centre(pr) if pr.get("kind") in ("region", "height") and "level" in pr else None
        if c is None or not g.get("exemplars"):
            continue
        ek = np.array([keyof(ar, str(Path(e["run"]) / "store"), e["tick"], e["body"]) for e in g["exemplars"]], np.int64)
        gm = model.moment(torch.stack([frames(model, feed, shift(ar, ek, o), dev) for o in (-20, -10, 0, 10, 20)], 1)).mean(0)
        cand = []
        for si, run in enumerate(ar.runs):
            if tel[si] is None:
                continue
            lv, pos = tel[si]
            R = min(run.R, len(lv))
            for b in ar.bodies["held"][si]:
                d = np.hypot(pos[:R, b, 0] - c[0], pos[:R, b, 2] - c[1])
                r = np.flatnonzero((lv[:R, b] == pr["level"]) & (d < near))
                cand += [(si, int(x), int(b), float(d[x])) for x in r]
        if len(cand) < 100:
            out[g["name"]] = {"frames": len(cand), "status": "unmeasured"}
            continue
        pick = [cand[i] for i in rng.choice(len(cand), min(n, len(cand)), replace=False)]
        k = np.array([x[:3] for x in pick], np.int64)
        dt = np.array([x[3] for x in pick])
        dl = (model.place(frames(model, feed, k, dev)) - gm).pow(2).mean(-1).numpy()
        grp = np.array([f"{ar.runs[x[0]].root.parent.name}/{x[2]}" for x in pick])
        out[g["name"]] = {"frames": len(pick), "bodies": len(set(grp)), "spearman": round(spearman(dl, dt), 4), "ci95": boot(grp, lambda i: spearman(dl[i], dt[i]), rng, 300)}
    return out


def collapse(z):
    f = z.flatten(0, 1).float()
    f = f[torch.randperm(len(f))[:20000]]
    s = torch.linalg.svdvals(f - f.mean(0))
    p = s / s.sum()
    return {"dim_std_mean": round(float(f.std(0).mean()), 4), "dim_std_min": round(float(f.std(0).min()), 4), "effective_rank": round(float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum())), 1), "dims": f.shape[1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--neg", type=int, default=6000)
    a = ap.parse_args()
    dev, rng, t0 = torch.device(a.device), np.random.default_rng(a.seed), time.time()
    torch.manual_seed(a.seed)
    st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    lr = Learner.build(st, None, a.device)
    model = lr.model.eval()
    ar = Archive(stores(), seed=a.seed)
    feed = Feed(ar, HIST)
    hitp = lr.calibrate(feed)
    model.eval()
    res = {"ckpt": a.ckpt, "step": st.get("step"), "split": "Archive held bodies (b % 6 == 5) of every clean store", "horizons": HORIZONS, "hist": HIST, "view_dims": model.v}
    W = feed.keys(a.n, L, "held", np.zeros(a.n, bool))
    w = embed(model, feed, W, dev)
    gw = [f"{ar.runs[s].root.parent.name}/{b}" for s, _, b in W]
    res["collapse"] = collapse(w["z"])
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        vp = torch.cat([model.view(w["z"][i:i + 64, :-1].to(dev), w["z"][i:i + 64, 1:].to(dev)).float().cpu() for i in range(0, len(w["z"]), 64)])
    vt = w["cam"][:, 1:] / CAMSCALE
    ok = torch.isfinite(vt).all(-1)
    vt, vp = vt[ok].clamp(-6, 6), vp[ok]
    res["view_r2"] = {"n": int(ok.sum()), "pan_tilt_zoom": [round(float(1 - (vp[:, c] - vt[:, c]).pow(2).sum() / (vt[:, c] - vt[:, c].mean()).pow(2).sum()), 4) for c in range(3)]}
    pred = {}
    for h in (1,) + HORIZONS:
        tgt = w["z"][:, HIST - 1 + h]
        zh = predict(model, w["z"], w["pad"], h, dev)
        em, ep = (zh - tgt).pow(2).mean(-1).numpy(), (w["z"][:, HIST - 1] - tgt).pow(2).mean(-1).numpy()
        pl = (model.place(zh) - model.place(tgt)).pow(2).mean(-1).numpy()
        red = lambda i: 1 - em[i].mean() / ep[i].mean()
        pred[h] = {"n": len(em), "model_err": round(float(em.mean()), 5), "persist_err": round(float(ep.mean()), 5), "reduction": round(float(red(np.arange(len(em)))), 4), "ci95": boot(gw, red, rng), "place_err": round(float(pl.mean()), 5)}
    res["prediction_vs_persistence"] = pred
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        zz = w["z"][:, :HIST].to(dev)
        lg = model.inverse(zz[:, :-model.m], zz[:, model.m:]).float()
        tg = model.targets(w["pad"][:, :HIST].to(dev), lg.shape[1])
    st_t = tg[..., 0].flatten()
    res["inverse_dynamics"] = {"stick_acc": round(float((lg[..., :25].argmax(-1) == tg[..., 0]).float().mean()), 4), "stick_majority": round(float((st_t == st_t.mode().values).float().mean()), 4),
                               "btn_acc": round(float(((lg[..., 25:] > 0).long() == tg[..., 1:]).float().mean()), 4), "btn_all_zero": round(float((tg[..., 1:] == 0).float().mean()), 4), "per_button": {}}
    for j, nm in enumerate(BUTTONS):
        y, x = tg[..., 1 + j].flatten().cpu().numpy(), lg[..., 25 + j].flatten().float().cpu().numpy()
        pr = x > 0
        au = rank_auc(x, y)
        res["inverse_dynamics"]["per_button"][nm] = {"press_rate": round(float(y.mean()), 5), "auc": round(au, 4) if au == au else None, "recall": round(float(pr[y > 0].mean()), 4) if y.any() else None, "precision": round(float(y[pr].mean()), 4) if pr.any() else None}
    X = xp_items(ar, rng)[:a.n]
    kx = np.array([(s, t, b) for s, t, b, *_ in X], np.int64).reshape(-1, 3)
    ka = np.array([(s, t2, b2) for s, _, _, _, t2, b2 in X], np.int64).reshape(-1, 3)
    x = embed(model, feed, kx, dev)
    alt = torch.cat([feed.read(ka[i:i + 64], L)["pad"] for i in range(0, len(ka), 64)])
    gx = [f"{ar.runs[s].root.parent.name}/{b}" for s, _, b in kx]
    btn = np.array([bool((x["pad"][i, HIST - 1:HIST - 1 + it[3], 1:] > 0).any()) for i, it in enumerate(X)])
    disc = {"n": len(X), "bodies": len(set(gx)), "xp_len_median": float(np.median([it[3] for it in X])) if X else None, "with_buttons": int(btn.sum())}
    for h in HORIZONS:
        tgt = x["z"][:, HIST - 1 + h]
        sh = x["pad"].clone()
        for i, it in enumerate(X):
            n = min(it[3], h)
            sh[i, HIST - 1:HIST - 1 + n] = alt[i, HIST - 1:HIST - 1 + n]
        ze, zs = predict(model, x["z"], x["pad"], h, dev), predict(model, x["z"], sh, h, dev)
        if h == max(HORIZONS):
            sh_full = sh
        ee, es = (ze - tgt).pow(2).sum(-1).numpy(), (zs - tgt).pow(2).sum(-1).numpy()
        A = auc(ee, es)
        ci = boot(gx, lambda i: auc(ee[i], es[i]), rng)
        disc[h] = {"auc": round(A, 4), "ci95": ci, "auc_with_buttons": round(auc(ee[btn], es[btn]), 4) if btn.any() else None, "auc_stick_only": round(auc(ee[~btn], es[~btn]), 4) if (~btn).any() else None,
                   "auc_place_latent": round(auc((model.place(ze) - model.place(tgt)).pow(2).sum(-1).numpy(), (model.place(zs) - model.place(tgt)).pow(2).sum(-1).numpy()), 4),
                   "identical_pads": round(float((sh == x["pad"]).all(-1).all(-1).float().mean()), 4), "pass": bool(A >= 0.65 and ci[0] > 0.55)}
    if model.slow is not None:
        se, ss = slowroll(model, x["z"], x["pad"], dev), slowroll(model, x["z"], sh_full, dev)
        ee, es = (se[:, 0] - se[:, 1]).pow(2).sum(-1).numpy(), (ss[:, 0] - se[:, 1]).pow(2).sum(-1).numpy()
        disc["slow_50"] = {"auc": round(auc(ee, es), 4), "ci95": boot(gx, lambda i: auc(ee[i], es[i]), rng), "note": "slow state two 25-tick blocks after the chunk start, executed vs shuffled pads, against the real block-end state"}
    res["ii_xp_discrimination"] = disc
    res["policy_agreement"] = agreement(lr, w, dev)
    res["iii_events"] = score_events(model, feed, ar, dev, rng, a.neg)
    res["hit_calibration"] = hitp
    res["i_relation"] = score_relation(model, feed, ar, dev, rng, hitp)
    res["steer"] = score_steer(model, feed, ar, dev, rng)
    res["probe_ceiling_u"] = PROBE_CEILING_U
    res["sec"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out, "w"), indent=1)
    torch.save(st | {"hit": hitp}, str(Path(a.out).with_suffix(".pt")))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
