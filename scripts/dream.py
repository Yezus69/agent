import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import one as drv
from couch.agent.one import GAMMA, NMEM, NQ, micro_codes, move_name, move_prior, q_index, state
from ladder import POST
from landings import telemetry

W = 256
GP, GP_LAND, AIR = 0x008008A9, 0x0080023C, 0x800


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def feat(a):
    dev = torch.device(a.device)
    net, _ = drv.load_net(a.ckpt, dev)
    rng = np.random.default_rng(a.seed)
    for run in map(Path, a.rings):
        path = str(run / "learner_replay.npz")
        z = np.load(path)
        x = drv.npz_memmap(path, "x")
        mem = drv.npz_memmap(path, "mem") if "mem" in z.files else None
        c, n = x.shape[:2]
        t, off = int(z["t"]), int(json.load(open(run / "meta.json"))["off"])
        lo = max(0, t - c, off)
        A, r, dead, held, lit, lid, mode, sc, f = (np.asarray(z[k]) for k in ("a", "r", "dead", "h", "lit", "lid", "mode", "sc", "f"))
        r = r.astype(np.float32)
        hit = dead & (r > -a.death_cost + 1e-3)
        r[hit] += -a.death_cost - np.minimum(r[hit], 0.0)
        d = np.arange(lo + W, t - a.n - 5)
        rows = np.concatenate([np.stack([d[ok], np.full(int(ok.sum()), b)], 1) for b in range(n)
                               for ok in [~held[(d + 1) % c, b] & lit[d % c, b] & lit[(d + 1) % c, b]]])
        prac = mode[(rows[:, 0] + 1) % c, rows[:, 1]] == 3
        near = np.zeros(len(rows), bool)
        for b in range(n):
            mb = np.flatnonzero(rows[:, 1] == b)
            db, pb = rows[mb, 0], rows[mb, 0][prac[mb]]
            if len(pb):
                j = np.searchsorted(pb, db)
                near[mb] = np.minimum(np.abs(db - pb[np.clip(j - 1, 0, len(pb) - 1)]), np.abs(pb[np.clip(j, 0, len(pb) - 1)] - db)) <= a.near
        keep, rest = np.flatnonzero(near), np.flatnonzero(~near)
        keep = rng.choice(keep, size=min(len(keep), a.cap), replace=False)
        take = rng.choice(rest, size=min(len(rest), a.others), replace=False)
        pick = np.sort(np.concatenate([keep, take]))
        dd, bb, pr = rows[pick, 0], rows[pick, 1], prac[pick]
        has1 = ~held[(dd + 4) % c, bb] & (lid[(dd + 3) % c, bb] == lid[dd % c, bb])
        code = micro_codes(A[(dd + 1) % c, bb], A[(dd + 4) % c, bb], has1)
        G = np.zeros(len(dd), np.float32)
        for k in range(a.n):
            G += np.float32(GAMMA ** k) * r[(dd + 1 + k) % c, bb]
        H = np.zeros((len(dd), net.d), np.float16)
        for j in range(0, len(dd), a.bs):
            dj, bj = dd[j:j + a.bs], bb[j:j + a.bs]
            win = (dj[:, None] - W + 1 + np.arange(W)[None]) % c
            bt = {k: torch.as_tensor(np.ascontiguousarray(arr[win, bj[:, None]])).to(dev) for k, arr in (("x", x), ("a", A), ("sc", sc), ("f", f))}
            bt["mem"] = (torch.as_tensor(np.ascontiguousarray(mem[win[:, 0], bj])).to(dev)[:, None] if mem is not None
                         else torch.zeros(len(dj), 1, NMEM, device=dev))
            with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16):
                H[j:j + a.bs] = state(net, bt, W)[:, -1].float().cpu().numpy()
        name = run.parent.parent.name
        np.savez(Path(a.out) / f"feat_{name}.npz", H=H, code=code, G=G, d=dd, b=bb, prac=pr, off=off, run=str(run))
        print(json.dumps({"ring": name, "rows": int(len(dd)), "practice": int(pr.sum()), "lo": int(lo), "t": t}), flush=True)


def head(d, out):
    m = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, out))
    nn.init.zeros_(m[-1].weight)
    nn.init.zeros_(m[-1].bias)
    return m


def predict(m, H, C, dev, duel, bs=8192):
    out = []
    with torch.no_grad():
        for j in range(0, len(H), bs):
            o = m(torch.as_tensor(H[j:j + bs], device=dev).float())
            out.append((o.gather(-1, torch.as_tensor(C[j:j + bs], device=dev)[:, None])[:, 0] + o[:, NQ] if duel else o[:, 0]).cpu().numpy())
    return np.concatenate(out)


def train(H, C, Y, dev, duel, epochs, a, val=None):
    torch.manual_seed(a.seed)
    m = head(H.shape[1], NQ + 1 if duel else 1).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    Ht, Ct, Yt = (torch.as_tensor(v, device=dev) for v in (H, C, Y))
    rng = np.random.default_rng(a.seed)
    hist = []
    for ep in range(epochs):
        for idx in np.array_split(rng.permutation(len(H)), max(1, len(H) // a.bs)):
            o = m(Ht[idx].float())
            p = o.gather(-1, Ct[idx][:, None])[:, 0] + o[:, NQ] if duel else o[:, 0]
            loss = F.huber_loss(p, Yt[idx], delta=1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if val is not None:
            hist.append(float(np.mean((predict(m, *val[:2], dev, duel) - val[2]) ** 2)))
    return m, hist


def r2(p, y):
    return 1.0 - float(np.mean((p - y) ** 2)) / float(np.var(y))


def vocab_probs(prior, qrow, mix, temp):
    ks = sorted(prior)
    q = np.array([qrow[q_index(k)] for k in ks])
    pq = np.exp((q - q.max()) / temp)
    p0 = np.array([prior[k] for k in ks])
    return ks, (1.0 - mix) * pq / pq.sum() + mix * p0 / p0.sum(), q


def fam(c):
    return move_name(int(c))


def fit(a):
    dev = torch.device(a.device)
    data = {p.stem[5:]: dict(np.load(p)) for p in sorted(Path(a.out).glob("feat_*.npz"))}
    tr = [k for k in data if k != a.hold]
    cat = lambda ks, f: np.concatenate([data[k][f] for k in ks])
    Htr, Ctr, Ytr = cat(tr, "H"), np.array([q_index(c) for c in cat(tr, "code")]), slog(cat(tr, "G")).astype(np.float32)
    ho = data[a.hold]
    Hh, Ch, Yh, Bh = ho["H"], np.array([q_index(c) for c in ho["code"]]), slog(ho["G"]).astype(np.float32), ho["b"]
    full, hist = train(Htr, Ctr, Ytr, dev, True, a.epochs, a, val=(Hh, Ch, Yh))
    best = int(np.argmin(hist)) + 1
    full, _ = train(Htr, Ctr, Ytr, dev, True, best, a)
    base, _ = train(Htr, Ctr, Ytr, dev, False, best, a)
    pf, pb = predict(full, Hh, Ch, dev, True), predict(base, Hh, Ch, dev, False)
    rng = np.random.default_rng(a.seed)
    bodies = np.unique(Bh)
    boots = []
    for _ in range(1000):
        sel = np.concatenate([np.flatnonzero(Bh == b) for b in rng.choice(bodies, len(bodies))])
        boots.append(r2(pf[sel], Yh[sel]) - r2(pb[sel], Yh[sel]))
    out = {"rings": {k: {"rows": int(len(v["G"])), "practice": int(v["prac"].sum())} for k, v in data.items()}, "hold": a.hold, "epochs": best,
           "val_mse_by_epoch": [round(v, 5) for v in hist], "r2_full": round(r2(pf, Yh), 4), "r2_state": round(r2(pb, Yh), 4),
           "delta_r2": round(r2(pf, Yh) - r2(pb, Yh), 4), "delta_r2_ci": [round(float(np.percentile(boots, q)), 4) for q in (2.5, 97.5)]}
    net, _ = drv.load_net(a.ckpt, dev)
    with torch.no_grad():
        ap = torch.cat([net.adv(torch.as_tensor(Hh[j:j + 8192], device=dev).float()).float().softmax(-1) for j in range(0, len(Hh), 8192)]).cpu().numpy()
        qa = torch.cat([full(torch.as_tensor(Hh[j:j + 8192], device=dev).float()) for j in range(0, len(Hh), 8192)]).cpu().numpy()
    maxadv, pc, pq_ = [], [], []
    for i in range(len(Hh)):
        tm = [int(c) for c in np.argsort(-ap[i])[:4] if c and ap[i, c] >= a.adv_min]
        pr = move_prior(tm)
        ks, p, q = vocab_probs(pr, qa[i], a.q_mix, a.q_temp)
        _, p0, _ = vocab_probs(pr, np.zeros(NQ + 1), a.q_mix, a.q_temp)
        maxadv.append(float(q.max()))
        pc.append(dict(zip(ks, p0)))
        pq_.append(dict(zip(ks, p)))
    maxadv = np.array(maxadv)
    q_go = float(np.percentile(maxadv, 100 * a.go_q))
    out["q_go_hold"] = round(q_go, 4)
    D = telemetry(Path(ho["run"].item() if hasattr(ho["run"], "item") else str(ho["run"])))
    s = ho["d"] - int(ho["off"]) - 1
    ok = (s >= 0) & (s + 31 < len(D["level"]))
    lv, pos, act = D["level"], D["pos"], D["action"].astype(np.int64)
    dp = np.where(lv == 9, np.hypot(pos[..., 0] - POST[0], pos[..., 2] - POST[1]), np.inf)
    y, air = pos[..., 1], (act & AIR) > 0
    on_top = (dp < 48) & ~air & (y > 800)
    beside = (dp >= 60) & (dp < 200) & ~air & (y < 800)
    land_post = (act == GP_LAND) & (dp < 60) & (y > 800)
    sv, bv = np.clip(s, 0, len(lv) - 1), Bh
    cls = np.where(~ok, "none", np.where(on_top[sv, bv], "on_top", np.where(beside[sv, bv], "beside", "other")))
    fut = lambda m_: np.array([bool(m_[sv[i] + 1:sv[i] + 31, bv[i]].any()) if ok[i] else False for i in range(len(sv))])
    pound3, top3 = fut(land_post), fut(on_top)
    surg = {}
    for k_ in ("on_top", "beside", "other"):
        m_ = cls == k_
        if not m_.any():
            continue
        famc, famq = {}, {}
        for i in np.flatnonzero(m_):
            for c_, v in pc[i].items():
                famc[fam(c_)] = famc.get(fam(c_), 0.0) + v / m_.sum()
            for c_, v in pq_[i].items():
                famq[fam(c_)] = famq.get(fam(c_), 0.0) + v / m_.sum()
        codes = ho["code"][m_]
        per = {}
        for c_ in np.unique(codes):
            mm = m_ & (ho["code"] == c_)
            if mm.sum() >= 15:
                per[fam(c_)] = {"n": int(mm.sum()), "G_mean": round(float(Yh[mm].mean()), 3), "adv_mean": round(float(qa[mm, q_index(c_)].mean()), 3),
                                "pound_3s": round(float(pound3[mm].mean()), 3), "top_3s": round(float(top3[mm].mean()), 3)}
        if len(per) >= 3:
            g = np.array([v["G_mean"] for v in per.values()])
            q = np.array([v["adv_mean"] for v in per.values()])
            rho = float(np.corrcoef(np.argsort(np.argsort(g)), np.argsort(np.argsort(q)))[0, 1])
        else:
            rho = None
        surg[k_] = {"decisions": int(m_.sum()), "practice": int(ho["prac"][m_].sum()), "trigger_rate": round(float((maxadv[m_] > q_go).mean()), 4),
                    "spearman_adv_vs_realised": None if rho is None else round(rho, 3), "executed": per,
                    "pick_control_top": dict(sorted(((k2, round(v2, 3)) for k2, v2 in famc.items()), key=lambda t_: -t_[1])[:6]),
                    "pick_q_top": dict(sorted(((k2, round(v2, 3)) for k2, v2 in famq.items()), key=lambda t_: -t_[1])[:6])}
    out["surgery_hold"] = surg
    Hall, Call, Yall = cat(list(data), "H"), np.array([q_index(c) for c in cat(list(data), "code")]), slog(cat(list(data), "G")).astype(np.float32)
    final, _ = train(Hall, Call, Yall, dev, True, best, a)
    with torch.no_grad():
        qall = torch.cat([final(torch.as_tensor(Hall[j:j + 8192], device=dev).float()) for j in range(0, len(Hall), 8192)]).cpu().numpy()
        apall = torch.cat([net.adv(torch.as_tensor(Hall[j:j + 8192], device=dev).float()).float().softmax(-1) for j in range(0, len(Hall), 8192)]).cpu().numpy()
    mx = np.array([max(qall[i, q_index(c)] for c in move_prior([int(c) for c in np.argsort(-apall[i])[:4] if c and apall[i, c] >= a.adv_min]))
                   for i in range(len(Hall))])
    out["q_go"] = round(float(np.percentile(mx, 100 * a.go_q)), 4)
    s_ = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    s_["net"] = dict(s_["net"]) | {"q." + k: v.detach().cpu() for k, v in final.state_dict().items()}
    s_["opt"] = None
    s_["dream"] = {"epochs": best, "rings": sorted(data), "q_go": out["q_go"]}
    torch.save(s_, Path(a.out) / "dream.pt")
    json.dump(out, open(Path(a.out) / "dream.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("feat", "fit"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rings", nargs="*", default=[])
    ap.add_argument("--hold", default="O18-dense")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--near", type=int, default=100, help="keep every decision within this many ticks of one of the body's own practice decisions")
    ap.add_argument("--cap", type=int, default=200000)
    ap.add_argument("--others", type=int, default=10000)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--death-cost", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--adv-min", type=float, default=0.15)
    ap.add_argument("--q-mix", type=float, default=0.5)
    ap.add_argument("--q-temp", type=float, default=0.2)
    ap.add_argument("--go-q", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if a.cmd == "fit":
        a.bs = 2048
    Path(a.out).mkdir(parents=True, exist_ok=True)
    feat(a) if a.cmd == "feat" else fit(a)


if __name__ == "__main__":
    main()
