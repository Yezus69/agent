import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.propose import LAGS, Proposer, features


def read_slices(folder):
    files = sorted(folder.glob("*.npz"))
    bounds = np.array([list(map(int, f.stem.split("-"))) for f in files])
    if not len(files) or np.any(bounds[:-1, 1] != bounds[1:, 0]):
        raise ValueError(f"missing contiguous slices in {folder}")
    lo, hi = int(bounds[0, 0]), int(bounds[-1, 1])
    arrays = {}
    for f, (start, end) in zip(files, bounds):
        with np.load(f) as rows:
            for k in rows.files:
                values = rows[k]
                if k not in arrays:
                    arrays[k] = np.empty((hi-lo,) + values.shape[1:], values.dtype)
                arrays[k][start-lo:end-lo] = values
    return lo, arrays


def read_tape(folder):
    head = np.load(folder/"head.npy", mmap_mode="r")
    src = {k:np.load(folder/(k+".npy"), mmap_mode="r") for k in ("tok","vw","ok","cut","lit","lid","rew","gr","ga")}
    end = int(head[0])
    lo = max(0,end-min(len(src["tok"]),len(src["lid"])))
    rows = np.arange(lo,end-400)
    if not len(rows):
        raise ValueError(f"{folder}: no mature tape rows")
    d = {k:a[rows%len(a)] for k,a in src.items() if k != "tok"}
    d["pooled"] = np.stack([src["tok"][t%len(src["tok"])].mean((1,2),dtype=np.float32) for t in rows]).astype(np.float16)
    if end != int(head[0]):
        raise ValueError("expected a closed tape")
    return lo,d


def novelty(vw, stored, queries, span, place, count, at_assignment=False):
    keys = np.array(sorted(set(queries)), dtype=np.int32).reshape(-1, 3 if at_assignment else 2)
    clocks = keys[:, 2] if at_assignment else keys[:, 0]
    counts = np.zeros(len(keys), dtype=np.int32)
    for block in np.unique(clocks // 128):
        ii = np.flatnonzero(clocks // 128 == block)
        times, bodies = keys[ii,:2].T
        memory = clocks[ii]
        start, end = int(memory.min()) - span + 1, int(memory.max()) + 1
        assert start >= 0
        bank_t, bank_b = np.where(stored[start:end])
        bank_t += start
        for first in (True, False):
            ids = np.flatnonzero((bank_t % 8 == 0) == first)
            for batch in np.array_split(ids, max(1, (len(ids)+8191)//8192)):
                active = np.flatnonzero(counts[ii] < count)
                if not len(active):
                    break
                query = vw[times[active],bodies[active]].astype("f")
                t, b = bank_t[batch], bank_b[batch]
                hit = query @ vw[t,b].astype("f").T >= place
                age = memory[active,None] - t
                hit &= (age >= 0) & (age < span)
                if not at_assignment:
                    hit &= (b != bodies[active,None]) | (age >= 300)
                counts[ii[active]] += hit.sum(1)
    return {tuple(k): min(int(n), count) for k,n in zip(keys,counts)}


def extract(actor, slices):
    lo, d = read_tape(slices) if (slices/"head.npy").is_file() else read_slices(slices)
    cfg = json.loads((actor / "config.json").read_text())
    bank = int(cfg["goal_ring"])
    if cfg["reach_pay"] or cfg["rt"]:
        raise ValueError("expected game-only ordinary reward on lock-step receipts")
    hi = len(d["lit"])
    store = d["lit"].copy()
    for line in (actor/"lives.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["why"] == "restart" and 0 <= e["end"]-lo < hi:
            store[e["end"]-lo,e["body"]] = False
    queries, attempts = set(), []
    for line in (actor/"events.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["kind"] != "reach" or e["source"] != "fork" or e["arm"] != "a" or e["why"] == "shutdown":
            continue
        t, end, g = e["tick"]-lo, e["end"]-lo, e["goal_ticks"][0]-lo
        b, donor = e["body"], e["goal_bodies"][0]
        if not bank-1 <= g < t < end < hi or t + cfg["goal_dead"] + 30 >= hi:
            continue
        if not (d["ok"][t,b] and store[t,b] and store[g,donor]):
            continue
        tail = []
        for q in range(g+1,min(g+31,t)):
            if not store[q,donor] or d["lid"][q,donor] != d["lid"][g,donor]:
                break
            tail.append(q)
        slots = [(tail[l-1],donor) for l in LAGS if l <= len(tail)]
        hit = e["hit"]-lo
        arrived = e["hit"] >= 0 and t < hit <= end and (d["ga"][t:hit,b] == e["id"]).all()
        arrived = bool(arrived and d["gr"][hit-1,b] == 1 and d["ok"][t:hit,b].all() and not d["cut"][t:hit,b].any()
                       and (d["lid"][t:hit+1,b] == d["lid"][t,b]).all())
        follow = []
        paid = False
        if arrived:
            for q in range(hit+1,hit+31):
                if not d["ok"][q-1,b] or d["cut"][q-1,b] or not store[q,b] or d["lid"][q,b] != d["lid"][hit,b]:
                    break
                follow.append((q,b))
                paid |= bool(d["rew"][q,b] > 0)
        queries.update(slots)
        queries.update(follow)
        valid_path = d["ok"][t:end,b] & (d["lid"][t:end,b] == d["lid"][t,b])
        broken = np.flatnonzero(~valid_path | d["cut"][t:end,b])
        last = min(end, t+int(broken[0])+int(d["cut"][t+broken[0],b])) if len(broken) else end
        spent = max(1, (follow[-1][0] if follow else last) - t)
        attempts.append((t,b,e["id"],g,donor,slots,follow,paid,int(arrived),spent))
    freq = novelty(d["vw"],store,queries,bank,cfg["goal_place"],cfg["goal_new"])
    full_queries = {(*p,a[0]) for a in attempts for p in a[6] if freq[p] == 0}
    full = novelty(d["vw"],store,full_queries,bank,cfg["goal_place"],1,at_assignment=True)
    dataset = []
    for t,b,gid,g,donor,slots,follow,paid,hit,spent in attempts:
        tail = np.broadcast_to(d["vw"][g,donor],(len(LAGS),d["vw"].shape[-1])).copy()
        flags = np.zeros(len(LAGS),bool)
        for j, pair in enumerate(slots):
            tail[j], flags[j] = d["vw"][pair], freq[pair]<cfg["goal_new"]
        mask = np.arange(len(LAGS)) < len(slots)
        x = features(*[torch.as_tensor(z[None]) for z in (d["vw"][t,b],d["vw"][g,donor],d["pooled"][g,donor],tail,flags,mask)])
        dynamic = any(freq[p] == 0 for p in follow)
        strict = any(freq[p] == 0 and full[(*p,t)] == 0 for p in follow)
        loose = any(freq[p] < cfg["goal_new"] for p in follow)
        mean_later = tail[mask].astype("f").mean(0) if mask.any() else np.zeros(tail.shape[-1], np.float32)
        dataset.append((x.numpy()[0],d["vw"][t,b],d["vw"][g,donor],mean_later,t+lo,b,gid,g+lo,donor,hit,paid,strict,dynamic,loose,spent*.1))
    if not dataset:
        raise ValueError(f"{actor}: no forward assignments after full history")
    return {k:np.array(v) for k,v in zip(("x","here","goal","mean_later","t","b","gid","g","donor","hit","pay","new","dynamic","loose","seconds"),zip(*dataset))}


def fit(x, hit, y, seconds):
    model = Proposer()
    center, scale = x.mean(0), x.std(0).clip(.01)
    z = ((x-center)/scale).clip(-6,6).astype(np.float64)
    z = np.column_stack((z, np.ones(len(x))))
    coef = []
    for target, idx, duration in ((hit, np.ones(len(y),bool), False), (y, hit.astype(bool), False), (seconds, np.ones(len(y),bool), True)):
        a, obs = z[idx], target[idx].astype(np.float64)
        pseudo = (obs.sum()+.5)/(len(obs)+1.)
        initial = np.zeros(z.shape[1])
        initial[-1] = np.log(max(pseudo,1.e-8)) if duration else np.log(pseudo/(1-pseudo))
        def objective(w):
            s = a @ w
            m = np.exp(s) if duration else expit(s)
            loss = (m-obs*s).sum() if duration else (np.logaddexp(0,s)-obs*s).sum()
            reg = 12 * w.copy()
            reg[-1] = .1*(w[-1]-initial[-1])
            penalty = 6 * (w[:-1] @ w[:-1]) + .05*(w[-1]-initial[-1])**2
            return loss+penalty, a.T@(m-obs)+reg
        opt = minimize(objective, initial, jac=True, method="L-BFGS-B",options={"maxiter":300})
        if not opt.success or not np.isfinite(opt.x).all():
            raise RuntimeError(opt.message)
        coef.append(opt.x)
    with torch.no_grad():
        w = torch.tensor(np.array(coef),dtype=torch.float32)
        model.center.copy_(torch.from_numpy(center))
        model.scale.copy_(torch.from_numpy(scale))
        model.heads.weight.copy_(w[:,:-1])
        model.heads.bias.copy_(w[:,-1])
    return model.eval()


def metrics(ii, y, data):
    d = {k:data[k][ii] for k in ("hit","new","dynamic","pay","loose","seconds")}
    return dict(n=len(ii), hits=int(d["hit"].sum()), useful=int(y[ii].sum()), new=int(d["new"].sum()), dynamic=int(d["dynamic"].sum()),
                pay=int(d["pay"].sum()), loose=int(d["loose"].sum()), seconds=float(d["seconds"].sum()),
                per_hour=float(3600*y[ii].sum()/d["seconds"].sum()) if len(ii) else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--slices", type=Path)
    source.add_argument("--tapes", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/"proposer.pt").exists():
        ap.error("use a new output folder for each fit")
    ds, sizes = [], []
    source = args.slices or args.tapes or args.run / "tapes"
    folders = sorted(p for p in source.glob("A*") if p.is_dir())
    names = [p.name.split("-")[0] for p in folders]
    if len(set(names)) != len(names):
        ap.error(f"{source}: multiple tape folders for the same actor")
    if len(names) < 2:
        ap.error(f"{source}: need at least two fleets for actor-held-out fitting")
    for name, actor in zip(names,folders):
        fleet = args.run/name
        sizes.append(int(json.loads((fleet/"config.json").read_text())["envs"]))
        data = extract(fleet, actor)
        print(actor.name,len(data["b"]),int(data["hit"].sum()),flush=True)
        data["actor"] = np.full(len(data["b"]),len(ds))
        ds.append(data)
    d = {k:np.concatenate([row[k] for row in ds]) for k in ds[0]}
    y = d["pay"] | d["new"]
    rate = np.zeros(len(y))
    tier = np.zeros(len(y),int)
    predictions = np.zeros((len(y),3))
    reach_tier, cosine_tier = tier.copy(), tier.copy()
    for a in np.unique(d["actor"]):
        test = np.flatnonzero(d["actor"]==a)
        train = np.flatnonzero(d["actor"]!=a)
        net = fit(d["x"][train],d["hit"][train],y[train],d["seconds"][train])
        torch.save(net.state_dict(),args.out/f"held_{names[a]}.pt")
        x = torch.from_numpy(d["x"][test])
        rate[test] = net(x).detach().numpy()
        hit, after, cost = net.heads(((x-net.center)/net.scale).clamp(-6,6)).detach().unbind(-1)
        pred = torch.stack((hit.sigmoid(), after.sigmoid(), cost.clamp(-4,10).exp()),-1).numpy()
        predictions[test] = pred
        for rank, group in ((rate[test],tier), (pred[:,0]/pred[:,2],reach_tier), (d["x"][test,0],cosine_tier)):
            for j, part in enumerate(np.array_split(test[np.argsort(rank,kind="stable")],3)):
                group[part] = j
    offsets = np.r_[0,np.cumsum(sizes)[:-1]]
    body = offsets[d["actor"]]+d["b"]
    rng = np.random.default_rng(18112027)
    stats = {}
    for j in range(3):
        ii = np.flatnonzero(tier==j)
        stats[str(j)] = metrics(ii,y,d)
    res = []
    for _ in range(5000):
        sampled = np.concatenate([off+rng.integers(n,size=n) for off,n in zip(offsets,sizes)])
        w = np.bincount(sampled,minlength=sum(sizes))[body]
        elapsed = [w[tier==j] @ d["seconds"][tier==j] for j in (0,2)]
        if min(elapsed) > 0:
            rates = [3600*(w[tier==j] @ y[tier==j])/s for j,s in zip((0,2),elapsed)]
            res.append(rates[1]-rates[0])
    matches = []
    for a in np.unique(d["actor"]):
        ii = np.flatnonzero(d["actor"]==a)
        here = d["here"][ii].astype("f")
        available = np.ones(len(ii),bool)
        for i,sims in enumerate(here @ here.T):
            if not available[i]:
                continue
            options = np.flatnonzero(available & (body[ii] != body[ii[i]]) & (sims >= .85))
            if len(options):
                j = options[np.argmax(sims[options])]
                available[[i,j]] = False
                matches.append(sorted((ii[i],ii[j]),key=lambda q:rate[q]))
    pairs = np.array(matches,dtype=int).reshape(-1,2)
    report = dict(all=metrics(np.arange(len(y)),y,d),terciles=stats,top_minus_bottom_ci95=np.quantile(res,[.025,.975]).tolist() if res else None,
                  matched_lower=metrics(pairs[:,0],y,d),matched_higher=metrics(pairs[:,1],y,d),
                  per_actor={str(a):metrics(np.flatnonzero(d["actor"]==a),y,d) for a in np.unique(d["actor"])})
    report["reach_only_top"] = metrics(np.flatnonzero(reach_tier==2),y,d)
    report["cosine_top"] = metrics(np.flatnonzero(cosine_tier==2),y,d)
    report["expected"] = dict(hits=float(predictions[:,0].sum()), useful=float((predictions[:,0]*predictions[:,1]).sum()), seconds=float(predictions[:,2].sum()))
    final = fit(d["x"],d["hit"],y,d["seconds"])
    torch.save(final.state_dict(),args.out/"proposer.pt")
    np.savez_compressed(args.out/"held.npz",**d,rate=rate,tier=tier,pairs=pairs)
    (args.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    main()
