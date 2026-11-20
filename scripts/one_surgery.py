import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import EFF, EYES, INTRINSIC, POLICY, STILL, TRUNK, Tape, TwoHot, brain, entropy, kl_probs, load_net, logp, parts, policy, probs, returns, tape_windows, trunk_hash, weights_hash

PARTS = {"trunk": TRUNK, "policy": POLICY, "critic": ("v.", "rs_v."), "reach": ("reach.",), "world_model": ("wm.",)}


def change(a, b, missing):
    a, b = a.state_dict(), b.state_dict()
    out = {}
    for name, pre in PARTS.items():
        keys = [k for k in b if k.startswith(pre) and k not in missing]
        num = sum(float((b[k].float() - a[k].float()).square().sum()) for k in keys)
        den = sum(float(a[k].float().square().sum()) for k in keys)
        out[name] = round((num / max(den, 1e-12)) ** 0.5, 6) if keys else None
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="what a training run changed in One: weights per part, the policy on recorded decisions, the critic against real returns, and the reach head")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--tapes", nargs="+", required=True, help="tape folders written by actors (pool/<actor>)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--T", type=int, default=200)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--reach-init", default="", help="reach weights for a start checkpoint that has none")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device(a.device)
    s, _, missing = load_net(a.start, dev)
    if a.reach_init and any(k.startswith("reach.") for k in missing):
        s.reach.load_state_dict(torch.load(a.reach_init, map_location=dev, weights_only=False)["reach"])
        missing = [k for k in missing if not k.startswith("reach.")]
    e, state, end_missing = load_net(a.end, dev)
    reward = state.get("recipe")
    del state
    missing = set(missing) | set(end_missing) | (s.state_dict().keys() ^ e.state_dict().keys())
    goals = s.goals is not None or e.goals is not None
    history = max([EFF] + [m.goals.far_span for m in (s, e) if m.goals is not None and m.goals.far is not None])
    th, rng = TwoHot().to(dev), np.random.default_rng(0)
    tapes = [Tape(p) for p in a.tapes]
    eyes = weights_hash(s.state_dict(), EYES)[:12]
    if weights_hash(e.state_dict(), EYES)[:12] != eyes:
        raise ValueError("surgery requires the same frozen eyes")
    trunks = {trunk_hash(s), trunk_hash(e)}
    groups = {}
    for tp in tapes:
        if goals and not tp.meta.get("goals"):
            continue
        if reward and not any(reward.get(k) for k in INTRINSIC) and not tp.use_reward(reward, events=e.objective_first):
            raise ValueError(f"{tp.path}: missing compatible native reward observations")
        groups.setdefault(tp.replay_burn(trunks, eyes), []).append(tp)
    burns = list(groups)
    widths = np.array([sum(np.maximum(tp.ready(400) - max(0, tp.t - tp.c + 1) - max(history, b) - a.T - 1, 0).sum() for tp in groups[b]) for b in burns])
    pick_rows, pick_gain = 0, 0.
    acc = {k: [] for k in ("kl", "still0", "still1", "ent0", "ent1", "press0", "press1", "dlogp_paid", "dlogp_unpaid", "executed_paid", "executed_unpaid", "v", "ret", "step", "pair")}
    for _ in range(a.batches):
        if not widths.sum():
            break
        burn = burns[0] if len(burns) == 1 else rng.choice(burns, p=widths / widths.sum())
        P = max(history, burn)
        bt = tape_windows(groups[burn], rng, 32, a.T, P, lag=400)
        if bt is None:
            break
        ret = np.stack([returns(bt["rew"][i], bt["cut"][i], bt["lid"][i], a.gamma, bt["ok"][i],
                                won=bt["won"][i], prices=e.objective_prices, closed=False) for i in range(len(bt["rew"]))])[:, P:P + a.T]
        if e.objective_first:
            ret = ret.sum(-1)
        bt = {k: torch.as_tensor(v).to(dev) for k, v in bt.items()}
        if goals and not bt["intent"][:, P:-1].any():
            continue
        qs = []
        for net in (s, e):
            if burn:
                with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                    bt["h"] = brain(net, bt)
            qs.append(parts(net, th, bt, P, a.gamma, executed_credit=True))
        q0, q1 = qs
        eligible = q0["valid"] & q1["valid"] & q0["f"]
        if not eligible.any():
            continue
        mu = bt["mu"][:, P:P + a.T]
        prev = slice(P - 1, P + a.T - 1)
        natural = eligible & mu.isfinite().all(-1) & (mu[..., -1] > 0) & (mu[..., -1] < 1)
        natural &= bt["ok"][:, prev] & ~bt["cut"][:, prev] & (bt["lid"][:, prev] == bt["lid"][:, P:P + a.T])
        executed = (q1["lp"] - q1["pick_lp"]) - (q0["lp"] - q0["pick_lp"])
        if s.goals is not None and e.goals is not None:
            picked = eligible & (q0["pick_mu"] < 0)
            pick_rows += int(picked.sum())
            pick_gain += float((q1["pick_lp"] - q0["pick_lp"])[picked].sum())
        acc["executed_paid"].append(executed[natural & (q0["r"] > 0)].cpu().numpy())
        acc["executed_unpaid"].append(executed[natural & (q0["r"] <= 0)].cpu().numpy())
        m = eligible & q0["sw"]
        paid = m & (q0["r"] > 0)
        acc["kl"].append(float(kl_probs(probs(q0["lg"]), q1["lg"])[m].mean()))
        for j, q in ((0, q0), (1, q1)):
            p, b, sw = policy(q["lg"])
            acc[f"still{j}"].append(float(p[..., STILL][m].mean()))
            acc.setdefault(f"switch{j}", []).append(float(sw[m].mean()))
            acc[f"ent{j}"].append(float(entropy(q["lg"])[m].mean()))
            acc[f"press{j}"].append(b[m].mean(0).cpu().numpy())
        dl = logp(q1["lg"], q1["a"], q1["sw"]) - logp(q0["lg"], q0["a"], q0["sw"])
        acc["dlogp_paid"].append(dl[paid].cpu().numpy())
        acc["dlogp_unpaid"].append(dl[m & ~paid].cpu().numpy())
        vm = q1["valid"].cpu().numpy() & np.isfinite(ret)
        acc["v"].append(q1["v"][:, :-1].cpu().numpy()[vm])
        acc["ret"].append(ret[vm])
        z = e.reach(bt["h"][:, P:].float())
        lit = bt["lit"][:, P:]
        near = lit[:, 1:] & lit[:, :-1] & (bt["lid"][:, P + 1:] == bt["lid"][:, P:-1]) & ~bt["cut"][:, P:-1]
        acc["step"].append(float((z[:, 1:] - z[:, :-1]).norm(dim=-1)[near].mean()))
        zf = z[lit]
        acc["pair"].append(float((zf - zf[torch.randperm(len(zf), device=dev)]).norm(dim=-1).median()))
    if not acc["v"]:
        out = {"weights": change(s, e, missing), "uncompared_weights": sorted(missing), "sampled_windows": 0}
        if goals:
            out["policy_comparison"] = "No sampled decisions had a recorded intention supported by both policies"
        print(json.dumps(out, indent=1))
        json.dump(out, open(a.out, "w"), indent=1)
        return
    v, r = np.concatenate(acc["v"]), np.concatenate(acc["ret"])
    corr = round(float(np.corrcoef(v, r)[0, 1]), 4) if v.size > 1 and np.ptp(v) and np.ptp(r) else None
    paid, unpaid = np.concatenate(acc["dlogp_paid"]), np.concatenate(acc["dlogp_unpaid"])
    ep, eu = np.concatenate(acc["executed_paid"]), np.concatenate(acc["executed_unpaid"])
    out = {"weights": change(s, e, missing), "uncompared_weights": sorted(missing), "policy_kl": round(float(np.mean(acc["kl"])), 5),
           "still": [round(float(np.mean(acc["still0"])), 4), round(float(np.mean(acc["still1"])), 4)],
           "entropy": [round(float(np.mean(acc["ent0"])), 4), round(float(np.mean(acc["ent1"])), 4)],
           "press_start": np.mean(acc["press0"], 0).round(4).tolist(), "press_end": np.mean(acc["press1"], 0).round(4).tolist(),
           "switch": [round(float(np.mean(acc["switch0"])), 4), round(float(np.mean(acc["switch1"])), 4)],
           "paid_rows": len(paid), "unpaid_rows": len(unpaid), "logp_change_paid_rows": round(float(paid.mean()), 5) if len(paid) else None,
           "logp_change_unpaid_rows": round(float(unpaid.mean()), 5) if len(unpaid) else None,
           "executed_pad": {"positive_rows": len(ep), "other_rows": len(eu), "positive_logp_change": float(ep.mean()) if len(ep) else None,
                            "other_logp_change": float(eu.mean()) if len(eu) else None},
           "critic_vs_return": {"rows": len(v), "corr": corr, "v_mean": round(float(v.mean()), 4) if len(v) else None, "return_mean": round(float(r.mean()), 4) if len(r) else None},
           "reach": {"step_mean": round(float(np.mean(acc["step"])), 4), "pair_median": round(float(np.mean(acc["pair"])), 2)}}
    if goals:
        out["policy_comparison"] = "Pad conditional on recorded goal choices"
        out["captured_redraws_compared"] = pick_rows
        out["selector_logp_change"] = pick_gain / pick_rows if pick_rows else None
    print(json.dumps(out, indent=1))
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
