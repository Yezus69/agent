import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import EFF, NB, STICK, Tape, first_hit, load_net, replay_row
from couch.adapter.sm64 import stick_xy
from scripts.reach_exam import trajectories


def select(tapes, out):
    rng = np.random.default_rng(25112026)
    views, sticks, metadata = {}, {}, []
    for actor, tp in enumerate(tapes):
        ticks = np.arange(tp.t - tp.ct, tp.t)
        rows = ticks % tp.c
        for b in range(tp.n):
            u = 32 * actor + b
            if u % 3 != 2:
                continue
            valid = tp.lit[rows, b] & tp.ok[rows, b]
            life = tp.lid[rows, b]
            edges = valid[1:] & valid[:-1] & (life[1:] == life[:-1]) & ~tp.cut[rows[:-1], b]
            i = np.arange(tp.ct)
            span = np.minimum.accumulate(np.where(np.r_[edges, False], tp.ct, i)[::-1])[::-1] - i
            views[u] = np.array(tp.vw[ticks % tp.ct, b], np.float32)
            sticks[u] = tp.pad[rows, b, 0]
            metadata.extend((u, p, min(60, span[p])) for p in np.flatnonzero((span >= 20) & tp.fresh[rows, b]))

    us, ts, spans = rng.permutation(np.array(metadata, dtype=np.int32).reshape(-1, 3)).T
    starts = np.array([views[u][t] for u,t in zip(us, ts)], np.float32)
    available = np.ones(len(ts), bool)
    stats, pairs = Counter(eligible=len(ts)), []
    for k in range(0, len(ts), 96):
        sim = starts[k:k+96] @ starts.T
        for i, score in enumerate(sim, k):
            if not available[i]:
                continue
            a, s = us[i], ts[i]
            candidates = np.flatnonzero((score >= .904) & (us != a) & available)
            stats["with_candidates"] += int(bool(len(candidates)))
            if len(candidates) > 24:
                candidates = candidates[np.argpartition(-score[candidates], 23)[:24]]
            for m in candidates[np.argsort(-score[candidates], kind="stable")]:
                b, t = us[m], ts[m]
                lags = np.arange(20, min(spans[i], spans[m]) + 1)
                va, vb = views[a][s+lags], views[b][t+lags]
                bound = np.maximum.reduce((va @ starts[i], va @ starts[m], vb @ starts[i], vb @ starts[m], np.einsum("ij,ij->i", va, vb)))
                accepted = False
                for lag in rng.permutation(lags[bound < .804]):
                    branches = []
                    for u, p in ((a,s),(b,t)):
                        j = first_hit(views[u][p:p+lag+1], views[u][p+lag], .904)
                        if j < 2:
                            break
                        count = np.bincount(sticks[u][p:p+min(8,j)], minlength=STICK)
                        modes = np.flatnonzero(count == count.max())
                        if len(modes) != 1:
                            break
                        tp = tapes[u // 32]
                        start = tp.t - tp.ct + p
                        branches.append((u, start, start + lag, j, modes[0]))
                    if len(branches) == 2 and branches[0][-1] != branches[1][-1]:
                        pairs.append(branches)
                        available &= ~(((us == a) & (abs(ts - s) < 8)) | ((us == b) & (abs(ts - t) < 8)))
                        accepted = True
                        break
                if accepted:
                    break
    pairs = np.asarray(pairs, np.int32).reshape(-1, 2, 5)
    np.save(out / "fork_pairs.npy", pairs)
    return dict(stats, sealed_pairs=len(pairs), held_bodies=len(np.unique(pairs[:,:,0])))


def geometry(tapes, pairs, pilot):
    runs = [trajectories(pilot / f"A{i}", tp.t, tp.n) for i,tp in enumerate(tapes)]
    def distance(pair, col):
        refs = []
        for row in pair:
            u = row[0]
            levels, pos, valid = runs[u // 32]
            t, b = row[col] - 1, u % 32
            if not valid[t,b]:
                return np.nan
            refs.append((levels[t,b], pos[t,b]))
        return np.linalg.norm(refs[0][1] - refs[1][1]) if refs[0][0] == refs[1][0] else np.nan
    return np.array([[distance(pair,c) for c in (1,2)] for pair in pairs], np.float32).reshape(-1,2)


@torch.inference_mode()
def predict(net, tapes, pairs, device):
    out = []
    for k in range(0, len(pairs), 16):
        x, goals, h, ef, rs = [], [], [], [], []
        for pair in pairs[k:k+16]:
            for u,t,_,_,_ in pair:
                tp, b = tapes[u // 32], u % 32
                for v,_,q,_,_ in pair:
                    other = tapes[v // 32]
                    x.append(tp.tok[t % tp.ct,b])
                    goals.append(other.tok[q % other.ct,v % 32])
                    h.append(tp.h[t % tp.c,b])
                    history = (tp.pad[np.arange(t-EFF,t) % tp.c,b,1:1+NB] > 0).astype(np.float32)
                    ef.append(replay_row("ef", history.reshape(-1)))
                    rs.append(tp.rs[t % tp.c,b])
        x, goals, h, ef, rs = (torch.from_numpy(np.stack(g)).to(device) for g in (x,goals,h,ef,rs))
        with torch.autocast(device.type, torch.bfloat16):
            z = net.goal.encode(x, goals, h)
            base = net.act(h.float(), ef, rs.float())
            raw = net.goal.held(z).float()
            policy = base[:,:STICK] + net.goal.pad(z)[:,:STICK].float() + 3 * net.goal.steer(z, base)
        out.append(torch.stack((raw,policy),1).cpu().numpy().reshape(-1,2,2,2,STICK))
    return np.concatenate(out) if out else np.empty((0,2,2,2,STICK), np.float32)


def summarize(pairs, logits, probabilities):
    total = len(pairs)
    if total == 0:
        return dict(pairs=0, starts=0)
    a, b = [pairs[:,i,4][:,None] for i in (0,1)]
    best = logits.argmax(-1)
    changed = best[:,:,0] != best[:,:,1]
    xy = np.array([stick_xy(i) for i in range(STICK)])
    direction = ((xy[best[:,:,0]] - xy[best[:,:,1]]) * (xy[a] - xy[b])).sum(-1)
    correct = (best[:,:,0] == a) & (best[:,:,1] == b)
    reverse = (best[:,:,0] == b) & (best[:,:,1] == a)
    tied_top = ((logits == logits.max(axis=-1, keepdims=True)).sum(axis=-1) > 1).any(axis=-1)
    favor = np.take_along_axis(logits, a[:,:,None,None], -1)[...,0] - np.take_along_axis(logits, b[:,:,None,None], -1)[...,0]
    swing = favor[:,:,0] - favor[:,:,1]
    both = (favor[:,:,0] > 0) & (favor[:,:,1] < 0)
    wrong = (favor[:,:,0] < 0) & (favor[:,:,1] > 0)
    stats = np.stack((changed,correct,reverse,changed & ~correct & ~reverse,both,wrong,swing>0,swing==0,tied_top,direction>0,direction<0,swing),-1)
    names = ("changed", "correct", "reverse", "other_changes", "pair_correct", "pair_reverse", "positive_swing", "tied_swing", "tied_top", "vector_aligned", "vector_reversed", "swing")
    counts = dict(zip(names[:-1],stats.sum((0,1))[:-1].astype(int).tolist()))
    units, uid = np.unique(pairs[:,:,0], return_inverse=True)
    uid = uid.reshape(-1,2)
    rng = np.random.default_rng(25112027)
    bs = []
    for _ in range(50):
        draws = rng.multinomial(len(units),np.full(len(units),1/len(units)),size=100)
        w = draws[:,uid[:,0]] * draws[:,uid[:,1]]
        w = w[w.sum(1)>0]
        bs.extend(w @ stats.mean(1) / w.sum(1,keepdims=True))
    intervals = dict(zip(names,np.quantile(bs,[.025,.975],axis=0).T.tolist())) if bs else {}
    if bs:
        boot = np.asarray(bs)
        intervals["correct_minus_reverse"] = np.quantile(boot[:,1] - boot[:,2], [.025,.975]).tolist()
        intervals["pair_correct_minus_reverse"] = np.quantile(boot[:,4] - boot[:,5], [.025,.975]).tolist()
    propensity = np.take_along_axis(probabilities[:,:,None,:], best[:,:,:,None], axis=-1)[...,0]
    observed = np.take_along_axis(probabilities, pairs[:,:,4,None], axis=-1)
    counts["chosen_own_goal_stick"] = int((best == pairs[:,None,:,4]).sum())
    counts["chosen_either_goal_stick"] = int(((best == a[:,:,None]) | (best == b[:,:,None])).sum())
    support = dict(chosen_median=float(np.median(propensity)), chosen_below_one_percent=float((propensity < .01).mean()),
                   observed_median=float(np.median(observed)), observed_below_one_percent=float((observed < .01).mean()))
    return dict(pairs=total, starts=2*total, bodies=len(units), counts=counts, mean_swing=float(swing.mean()), body_ci95=intervals, usable_draws=len(bs), stick_draw_support=support)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("select","score"))
    ap.add_argument("--pilot", type=Path, default=Path("runs/lab/One-reach/20261118/pilot1"))
    ap.add_argument("--out", type=Path, default=Path("runs/lab/One-reach/20261118/advfit"))
    ap.add_argument("--pairs-from", type=Path)
    ap.add_argument("--device", choices=("cpu","cuda:2"), default="cuda:2")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    tapes = [Tape(str(p)) for p in sorted((args.pilot / "tapes").iterdir())]
    if args.step == "select":
        if (out / "fork_pairs.npy").exists():
            ap.error("pixel pairs already sealed")
        stats = select(tapes, out)
        pairs = np.load(out / "fork_pairs.npy")
        dist = geometry(tapes, pairs, args.pilot)
        np.save(out / "fork_distances.npy", dist)
        far = dist[:,1]>=300
        stats.update(same_level_readable=int(np.isfinite(dist[:,1]).sum()), separated=int(far.sum()), near_start_far_goal=int(((dist[:,0] <= 100) & far).sum()), far_bodies=len(np.unique(pairs[far,:,0])))
        (out / "fork_selection.json").write_text(json.dumps(stats,indent=2)+"\n")
        print(stats)
        return
    source = args.pairs_from or out
    pairs, dist = np.load(source / "fork_pairs.npy"), np.load(source / "fork_distances.npy")
    device = torch.device(args.device)
    torch.set_num_threads(4)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(min(1., 8e9 / torch.cuda.get_device_properties(device).total_memory), device)
    strata = dict(all=np.ones(len(pairs),bool), separated=dist[:,1]>=300, near_start_far_goal=(dist[:,1]>=300)&(dist[:,0]<=100))
    probabilities = np.array([[tapes[u//32].mu[t%tapes[u//32].c,u%32,:STICK] for u,t,_,_,_ in pair] for pair in pairs], np.float32)
    stats = {}
    for model in ("aligned","shuffled"):
        net, _, missing = load_net(out / f"{model}.pt", device)
        if any(k.startswith("goal.") for k in missing):
            raise ValueError(f"{model} checkpoint has an incomplete goal module")
        net.eval()
        logits = predict(net, tapes, pairs, device)
        np.save(out / f"fork_{model}.npy", logits)
        stats[model] = {s:{name:summarize(pairs[mask], logits[mask,:,:,i], probabilities[mask]) for i,name in enumerate(("head","policy"))} for s,mask in strata.items()}
    (out / "fork_scores.json").write_text(json.dumps(stats,indent=2)+"\n")
    print({k:v["separated"]["head"] for k,v in stats.items()})


if __name__ == "__main__":
    main()
