import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.crl import CRL, Prop, goalvec
from couch.agent.motor import H, Chunks, Dyn, Planner
from couch.agent.scorer import FORCED, ROW, Scorer
from couch.agent.trigger import auc

RUNS = Path("/home/yezus/agent/runs")
F_ = [25] + [2] * 8
BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
CFG = {"s3/x1K": (9601, "s3/x1K/dyn.pt"), "s4/gbR": (11, "hands/f5/dyn.pt")}
S, KS, COST, CTX, SPAN, K = 1024, (4, 9, 19), 3.0, 152, 40, 64


def held(b):
    return b % 6 == 5


class St:
    def __init__(self, name, dev):
        d, (seed, dyn) = RUNS / name, CFG[name]
        self.name, self.n = name, json.load(open(d / "store/meta.json"))["n"]
        V = lambda c, dt, sh: np.memmap(d / f"store/{c}.bin", dt, "r").reshape(-1, self.n, *sh)
        self.tok, self.foot, self.pad, self.flag = V("tok", np.int8, (15, 20, 64)), V("foot", np.float16, (5,)), V("pad", np.int8, (9,)), V("flag", np.uint8, ())
        tk = V("tick", np.int64, ())
        R = self.R = min(len(self.tok), len(self.foot), len(self.pad), len(self.flag), len(tk))
        self.tk = np.asarray(tk[:R, 0])
        cut = np.r_[0, np.flatnonzero(np.diff(self.tk) != 1) + 1, R]
        seg = np.repeat(np.arange(len(cut) - 1), np.diff(cut))
        self.start, self.end = cut[:-1][seg], cut[1:][seg]
        pl = np.fromfile(d / "plan.bin", ROW)
        pl = pl[:len(pl) // self.n * self.n].reshape(-1, self.n)
        pt = pl["tick"][:, 0].astype(np.int64)
        j = np.clip(np.searchsorted(pt, self.tk), 0, len(pt) - 1)
        ok = pt[j] == self.tk
        self.plan = np.zeros((R, self.n), ROW)
        self.plan["i"] = -1
        self.plan[ok] = pl[j[ok]]
        self.arms = tuple(json.load(open(d / "crl_arms.json"))["arms"])
        self.sc = Scorer(self.n, F_, BUTTONS, ("A", "B", "Z"), tempfile.mkdtemp(), seed=seed, arms=self.arms)
        self.ch, self.stops = Chunks(self.n, F_, seed), Planner(1, None).stops
        self.dyn = Dyn(F_).eval().to(dev)
        self.dyn.load_state_dict(torch.load(RUNS / dyn, map_location="cpu", weights_only=False)["dyn"])
        self.dev = dev

    def window(self, r0):
        sl = slice(r0, r0 + CTX + SPAN)
        return (torch.from_numpy(np.ascontiguousarray(self.tok[sl])), torch.nan_to_num(torch.from_numpy(np.asarray(self.foot[sl], np.float32))),
                torch.from_numpy(np.asarray(self.pad[sl], np.int64)), torch.from_numpy(np.asarray(self.flag[sl], np.int64)))


@torch.no_grad()
def embed(m, tok, foot, pad, flag, dev):
    L = tok.shape[0]
    p = torch.arange(L - 2)
    out = []
    for b in range(tok.shape[1]):
        tok3, foot3, prev = m.inputs(tok[None, :, b].to(dev), foot[None, :, b].to(dev), pad[None, :, b].to(dev), flag[None, :, b].to(dev), p[None].to(dev))
        with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
            out.append(m.embed(tok3[0], prev[0].long(), foot3[0]).float())
    return torch.stack(out, 1)


@torch.no_grad()
def state(m, e, pad, ix, bs, dev):
    E = torch.stack([e[i - 149:i, b] for i, b in zip(ix, bs)])
    P = torch.stack([pad[i - 149 + 2:i + 2, b] for i, b in zip(ix, bs)]).to(dev)
    with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
        bel = m.track(E, P)[:, -1]
        return m.start(torch.stack([e[i, b] for i, b in zip(ix, bs)]), bel).float()


@torch.no_grad()
def ccost(dyn, tok3, prev, foot3, futs, goals):
    out = []
    for j in range(0, len(futs), 8):
        pred = dyn.rollout(tok3[j:j + 8], prev[j:j + 8], foot3[j:j + 8], futs[j:j + 8])
        ks, g = torch.tensor(KS, device=pred.device), goals[j:j + 8]
        out.append(((pred[:, :, ks] - g[:, None, None]).norm(dim=-1) + COST * (ks + 1).float()).min(-1).values + (pred[:, :, -1] - g[:, None]).norm(dim=-1))
    return torch.cat(out)


def extract(m, st, n_win, rng, dev, pkeep):
    tr, ev = {k: [] for k in ("s", "g", "y", "w", "kind", "body")}, {k: [] for k in ("s", "g", "y", "fresh", "forced", "body", "tok3", "prev", "foot3", "goal", "allow", "cost", "pick", "arm")}
    lo = np.arange(st.R - CTX - SPAN - H)
    lo = lo[st.end[lo] >= lo + CTX + SPAN + H]
    chk, agree, first = [0, 0], [0, 0], [0, 0]
    for r0 in np.sort(rng.choice(lo, n_win, replace=False)):
        tok, foot, pad, flag = st.window(int(r0))
        e = embed(m, tok, foot, pad, flag, dev)
        for q in range(CTX, CTX + SPAN):
            r = int(r0) + q
            pl = st.plan[r]
            bs = np.flatnonzero(pl["i"] >= 0)
            if not len(bs):
                continue
            futs = st.sc.regen(st.ch, pl[bs], bs, S, st.stops, dev)
            ok = st.sc.check(futs).cpu().numpy() == pl["sum"][bs]
            chk[0] += int(ok.sum())
            chk[1] += len(bs)
            futs, bs = futs[torch.as_tensor(ok, device=dev)], bs[ok]
            if not len(bs):
                continue
            pk = pl["i"][bs].astype(np.int64)
            fresh = pk != S - 1
            exe = torch.from_numpy(np.asarray(st.pad[r:r + H, bs], np.int64)).permute(1, 0, 2).to(dev)
            com = futs[torch.arange(len(bs), device=dev), torch.as_tensor(pk, device=dev)]
            ix = q - 2
            s = state(m, e, pad, [ix] * len(bs), bs, dev)
            ft = foot[q, bs].to(dev)
            g = goalvec(ft, torch.as_tensor(np.stack([pl["gx"][bs], pl["gy"][bs]], 1).astype(np.float32), device=dev))
            f = torch.as_tensor(fresh, device=dev)
            first[0] += int((exe[f, 0] == com[f, 0]).all(-1).sum())
            first[1] += int(f.sum())
            hb = held(bs)
            tb = ~hb & np.array([st.arms[b % len(st.arms)] != "S" for b in bs])
            for kind, y, msk, w in ((0, com, tb & fresh, 1.0), (1, exe, tb, 0.25)):
                jt = torch.as_tensor(np.flatnonzero(msk), device=dev)
                if len(jt):
                    tr["s"].append(s[jt].half().cpu())
                    tr["g"].append(g[jt].cpu())
                    tr["y"].append(y[jt].to(torch.int8).cpu())
                    tr["w"].append(torch.full((len(jt),), w))
                    tr["kind"].append(torch.full((len(jt),), kind))
                    tr["body"].append(torch.as_tensor(bs[msk] + 1000 * (st.name == "s4/gbR")))
            jh = np.flatnonzero(hb & (rng.random(len(bs)) < pkeep))
            if not len(jh):
                continue
            jt = torch.as_tensor(jh, device=dev)
            tok3 = tok[q - 2:q + 1, bs[jh]].permute(1, 0, 2, 3, 4).to(dev)
            prev = pad[q - 2:q, bs[jh]].permute(1, 0, 2).to(dev)
            foot3 = foot[q - 2:q + 1, bs[jh]].permute(1, 0, 2).to(dev)
            goal = torch.as_tensor(np.stack([pl["gx"][bs[jh]], pl["gy"][bs[jh]]], 1).astype(np.float32), device=dev)
            cost = ccost(st.dyn, tok3, prev, foot3, futs[jt, :S - 1], goal)
            for j, c in zip(jh, cost.argmin(-1).cpu().numpy()):
                if fresh[j] and not pl["flag"][bs[j]] & FORCED:
                    agree[0] += int(c == pk[j])
                    agree[1] += 1
            al = np.unpackbits(pl["allow"][bs[jh]][:, None], 1, bitorder="little")[:, :8]
            for k, v in (("s", s[jt].cpu()), ("g", g[jt].cpu()), ("y", com[jt].to(torch.int8).cpu()), ("fresh", torch.as_tensor(fresh[jh])), ("forced", torch.as_tensor(pl["flag"][bs[jh]] & FORCED > 0)),
                         ("body", torch.as_tensor(bs[jh] + 1000 * (st.name == "s4/gbR"))), ("tok3", tok3.cpu()), ("prev", prev.cpu()), ("foot3", foot3.cpu()), ("goal", goal.cpu()), ("allow", torch.as_tensor(al)),
                         ("cost", cost.half().cpu()), ("pick", torch.as_tensor(pk[jh])), ("arm", torch.as_tensor([ord(st.arms[b % len(st.arms)]) for b in bs[jh]]))):
                ev[k].append(v)
    cat = lambda d: {k: torch.cat(v) for k, v in d.items() if v}
    return cat(tr), cat(ev), {"regen_ok": chk, "c_argmin_is_pick": agree, "first_tick_executed": first}


def nll(head, s, g, y):
    st, bt = head.logp(s, g, y)
    return -(st.sum(1) + bt.sum((1, 2)))


def train(tr, dev, steps, seed, perm, log):
    torch.manual_seed(seed)
    N = len(tr["s"])
    body = tr["body"].numpy()
    val = np.isin(body, np.unique(body)[np.random.default_rng(seed).permutation(len(np.unique(body)))[:max(1, len(np.unique(body)) // 10)]])
    y = tr["y"].long()
    if perm:
        rng = np.random.default_rng(seed + 1)
        for k in (0, 1):
            ix = np.flatnonzero(tr["kind"].numpy() == k)
            y[ix] = y[ix[rng.permutation(len(ix))]]
    s, g, w = tr["s"].float().to(dev), tr["g"].float().to(dev), tr["w"].float().to(dev)
    y = y.to(dev)
    ti, vi = np.flatnonzero(~val), np.flatnonzero(val & (tr["kind"].numpy() == 0))
    head = Prop(F_).to(dev)
    opt = torch.optim.AdamW(head.parameters(), 1e-3, weight_decay=0.01)
    best, keep, rng = float("inf"), None, np.random.default_rng(seed + 2)
    for step in range(steps + 1):
        if step % 250 == 0:
            head.eval()
            with torch.no_grad():
                v = float(torch.cat([nll(head, s[vi[j:j + 4096]], g[vi[j:j + 4096]], y[vi[j:j + 4096]]) for j in range(0, len(vi), 4096)]).mean())
            log({"perm": perm, "step": step, "val_nll": round(v, 3)})
            if v < best:
                best, keep = v, {k: x.detach().clone() for k, x in head.state_dict().items()}
            head.train()
        if step == steps:
            break
        b = torch.as_tensor(rng.choice(ti, 512), device=dev)
        loss = (nll(head, s[b], g[b], y[b]) * w[b]).sum() / w[b].sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    head.load_state_dict(keep)
    return head.eval(), {"train_rows": int(len(ti)), "val_rows": int(len(vi)), "best_val_nll": round(best, 3)}


def boot(units, f, n=2000, seed=0):
    us, rng = np.unique(units), np.random.default_rng(seed)
    by = {u: np.flatnonzero(units == u) for u in us}
    bs = [f(np.concatenate([by[u] for u in us[rng.integers(0, len(us), len(us))]])) for _ in range(n)]
    return [round(float(x), 4) for x in np.percentile(bs, [5, 95])]


@torch.no_grad()
def evaluate(heads, ev, sts, dev, seed=0):
    N, gen = len(ev["s"]), torch.Generator(dev).manual_seed(seed)
    cost = ev["cost"].float().numpy()
    best = {"rand256": cost[:, :256].min(1), "rand1023": cost.min(1)}
    rank, ll, tim = {}, {}, {}
    run = (ev["body"] >= 1000).long().numpy()
    for name, h in heads.items():
        cs, cg = [], []
        for st, sl in [(sts[r], torch.as_tensor(ix[j:j + 32])) for r in (0, 1) for ix in [np.flatnonzero(run == r)] for j in range(0, len(ix), 32)]:
            s, g = ev["s"][sl].float().to(dev), ev["g"][sl].float().to(dev)
            al = ev["allow"][sl].long().to(dev)[:, None, None]
            x = h.sample(s, g, K, gen)
            x[..., 1:] *= al
            gr = h.sample(s, g, 1, greedy=True)
            gr[..., 1:] *= al
            a = (ev["tok3"][sl].to(dev), ev["prev"][sl].to(dev), ev["foot3"][sl].to(dev))
            cs.append(ccost(st.dyn, *a, x, ev["goal"][sl].to(dev)).cpu())
            cg.append(ccost(st.dyn, *a, gr, ev["goal"][sl].to(dev)).cpu()[:, 0])
        cs, cg = torch.cat(cs).numpy(), torch.cat(cg).numpy()
        best[name + "192+64"] = np.minimum(cost[:, :192].min(1), cs.min(1))
        best[name + "959+64"] = np.minimum(cost[:, :959].min(1), cs.min(1))
        best[name + "_samples_only"] = cs.min(1)
        rank[name] = (cost[:, 54:] < cg[:, None]).mean(1)
        ll[name] = torch.cat([nll(h, ev["s"][j:j + 512].float().to(dev), ev["g"][j:j + 512].float().to(dev), ev["y"][j:j + 512].long().to(dev)).cpu() for j in range(0, N, 512)]).numpy()
        tim[name] = timing(h, ev, dev, gen)
    return best, rank, ll, tim


@torch.no_grad()
def timing(h, ev, dev, gen, n=128):
    y = ev["y"].long()
    btn = y[:, :, 1:4] > 0
    on = btn & ~torch.cat([torch.zeros_like(btn[:, :1]), btn[:, :-1]], 1)
    rows = [(i, b, int(on[i, 5:, b].nonzero()[0]) + 5) for i in range(len(y)) if ev["fresh"][i] for b in range(3) if on[i, 5:, b].any()]
    score, lab, unit = [], [], []
    for j in range(0, len(rows), 32):
        part = rows[j:j + 32]
        ii = torch.as_tensor([r[0] for r in part])
        x = h.sample(ev["s"][ii].float().to(dev), ev["g"][ii].float().to(dev), n, gen)
        xb = x[..., 1:4] > 0
        xo = (xb & ~torch.cat([torch.zeros_like(xb[:, :, :1]), xb[:, :, :-1]], 2)).float().mean(1).cpu().numpy()
        for (i, b, t), o in zip(part, xo):
            for tt in range(5, H):
                score.append(o[tt, b])
                lab.append(float(tt == t))
                unit.append(int(ev["body"][i]) * 100000 + i)
    return np.array(score), np.array(lab), np.array(unit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crl", default=str(RUNS / "s4/proposal/crl_base.pt"))
    ap.add_argument("--out", default=str(RUNS / "s4/proposal"))
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--windows", type=int, default=120, help="windows of 40 planned ticks x all bodies, split evenly over the runs")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--pkeep", type=float, default=0.2, help="share of held-out planned rows kept for the gate")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0, out, dev = time.time(), Path(a.out), torch.device(a.dev)
    torch.cuda.set_device(dev)
    logf = open(out / "gate.log", "a")
    log = lambda r: (logf.write(json.dumps(r | {"t": round(time.time() - t0, 1)}) + "\n"), logf.flush(), print(json.dumps(r), flush=True))
    m = CRL.load(a.crl, dev)
    sts = [St(nm, dev) for nm in CFG]
    feat = out / "feat.pt"
    if feat.exists():
        tr, ev, checks = torch.load(feat)
    else:
        rng, trs, evs, checks = np.random.default_rng(a.seed), [], [], {}
        for st in sts:
            nw = a.windows // len(sts)
            t, e, c = extract(m, st, nw, rng, dev, a.pkeep)
            trs.append(t)
            evs.append(e)
            checks[st.name] = c | {"windows": nw}
            log({"extract": st.name} | checks[st.name])
        tr = {k: torch.cat([t[k] for t in trs]) for k in trs[0]}
        ev = {k: torch.cat([e[k] for e in evs]) for k in evs[0]}
        torch.save((tr, ev, checks), feat)
    log({"train_rows": len(tr["s"]), "committed": int((tr["kind"] == 0).sum()), "eval_rows": len(ev["s"]), "eval_fresh": int(ev["fresh"].sum())})
    heads, info = {}, {}
    for name, perm in (("P", False), ("T", True)):
        heads[name], info[name] = train(tr, dev, a.steps, a.seed, perm, log)
        torch.save({"prop": heads[name].state_dict(), "factors": F_, "crl": a.crl, "twin": perm, "info": info[name]}, out / f"prop_{name}.pt")
    best, rank, ll, tim = evaluate(heads, ev, sts, dev)
    u = ev["body"].numpy()
    fr = ev["fresh"].numpy()
    d = lambda x, y: (lambda ix: float(np.mean(x[ix] - y[ix])))
    rep = {"rows": int(len(u)), "units": int(len(np.unique(u))), "fresh_rows": int(fr.sum()), "checks": checks, "heads": info, "seconds": None}
    rep["a_best_cost_mean"] = {k: round(float(v.mean()), 3) for k, v in best.items()}
    for base, arms in (("rand256", ("P192+64", "T192+64")), ("rand1023", ("P959+64", "T959+64"))):
        for k in arms:
            rep[f"a_{k}_minus_{base}"] = {"mean": round(d(best[k], best[base])(np.arange(len(u))), 4), "ci90": boot(u, d(best[k], best[base])), "better": round(float((best[k] < best[base] - 1e-3).mean()), 4)}
        p, t = arms
        rep[f"a_{p}_minus_{t}"] = {"mean": round(d(best[p], best[t])(np.arange(len(u))), 4), "ci90": boot(u, d(best[p], best[t]))}
    rep["b_greedy_rank"] = {k: {"median": round(float(np.median(v)), 4), "mean": round(float(v.mean()), 4), "ci90_mean": boot(u, lambda ix, v=v: float(v[ix].mean()))} for k, v in rank.items()}
    f = np.flatnonzero(fr)
    rep["c_nll_committed"] = {k: round(float(v[f].mean()), 3) for k, v in ll.items()} | {"P_minus_T": round(float((ll["P"][f] - ll["T"][f]).mean()), 3), "ci90": boot(u[f], lambda ix: float((ll["P"][f][ix] - ll["T"][f][ix]).mean()))}
    tu = {k: v[2] for k, v in tim.items()}
    rep["d_timing_auc"] = {k: round(float(auc(v[0], v[1])), 4) for k, v in tim.items()} | {"press_rows": int(tim["P"][1].sum())}
    bu = tim["P"][2] // 100000
    rep["d_timing_auc"]["P_minus_T_ci90"] = boot(bu, lambda ix: auc(tim["P"][0][ix], tim["P"][1][ix]) - auc(tim["T"][0][ix], tim["T"][1][ix]), n=500)
    rep["seconds"] = round(time.time() - t0, 1)
    json.dump(rep, open(out / "gate.json", "w"), indent=1)
    log({"done": rep["seconds"]})


if __name__ == "__main__":
    main()
