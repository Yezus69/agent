import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import (HORIZONS, OUTCOMES, PARTS, STICK, Tape, TwoHot, entropy, forced, forecast_loss, kl_probs, load_net, parts, pick_windows, policy, priced, probs,
                             read_window, stack_windows, unroll)

PRICES = dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0)


def moved(a, b):
    a, b = a.state_dict(), b.state_dict()
    out = {}
    for name, pre in PARTS.items():
        keys = [k for k in b if k.startswith(pre) and k in a and a[k].shape == b[k].shape]
        num = sum(float((b[k].float() - a[k].float()).square().sum()) for k in keys)
        den = sum(float(a[k].float().square().sum()) for k in keys)
        out[name] = round((num / max(den, 1e-12)) ** 0.5, 6) if keys else None
    return out


@torch.no_grad()
def read(end, tapes, dev, start=None, batches=16, B=8, T=192, P=448, prices=PRICES, gamma=0.995, seed=0):
    th, rng = TwoHot().to(dev), np.random.default_rng(seed)
    f = {arm: {k: [0.0, 0] for k in ("f_var",) + tuple(f"{c}{h}" for c in "fc" for h in HORIZONS)} for arm in ("true", "shuffled")}
    back = {arm: [0.0, 0.0, 0] for arm in f}
    told = {arm: {k: [0.0, 0.0, 0] for k in OUTCOMES} for arm in f}
    acc = {k: [] for k in ("taped", "drift", "ent", "ent0", "sw", "sw0", "btn_m", "btn_st", "v", "ret", "act_acc", "rc_loss", "rr_loss")}
    n = 0
    for i in range(batches):
        picks = pick_windows(tapes, rng, B, T, P)
        if picks is None:
            break
        bt = {k: torch.as_tensor(x).to(dev) for k, x in stack_windows([read_window(*p, T, P) for p in picks]).items()}
        bt["fresh"] = bt["fresh"] & ~forced(bt["mu"][..., -1].float())  # a burst's draw is not the policy's: the hindsight read scores the policy's own draws
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            h, views, prop = unroll(end, bt, P, views=True, return_prop=True)
            for arm in f:
                st = forecast_loss(end, h, bt, P, gen=torch.Generator(device=dev).manual_seed(seed * 1000 + i), shuffle=arm == "shuffled", views=views, prop=prop)[1]
                if arm == "true" and "act_acc" in st:
                    acc["act_acc"].append(st["act_acc"])
                    acc["rc_loss"].append(st["rc_loss"])
                    if "rr_loss" in st:
                        acc["rr_loss"].append(st["rr_loss"])
                for k in OUTCOMES:
                    if f"o_{k}" in st:
                        told[arm][k] = [told[arm][k][0] + st[f"o_{k}"] * st["o_pairs"], told[arm][k][1] + st[f"o_{k}_rate"] * st["o_pairs"], told[arm][k][2] + st["o_pairs"]]
                for k, x in st.items():
                    if k in f[arm]:
                        f[arm][k][0] += x * st["f_pairs"]
                        f[arm][k][1] += st["f_pairs"]
                if "hind" in st:
                    back[arm] = [back[arm][0] + st["hind"] * st["hind_pairs"], back[arm][1] + st["hind_prior"] * st["hind_pairs"], back[arm][2] + st["hind_pairs"]]
            h0 = unroll(start, bt, P) if start is not None else None
        q = parts(end, th, bt, h.float(), P, prices, gamma, prop=prop)
        mu = bt["mu"][:, P:P + T].float()
        m = q["valid"] & q["f"] & torch.isfinite(mu).all(-1) & (mu[..., :STICK].sum(-1) > 0)
        acc["taped"].append(kl_probs(mu.nan_to_num(0.5), q["lg"], end.floor)[m & ~forced(mu[..., -1])].cpu())
        acc["ent"].append(entropy(q["lg"], end.floor)[m].cpu())
        _, pb_end, sw_end = policy(q["lg"], end.floor)
        acc["sw"].append(sw_end[m].cpu())
        acc["btn_m"].append(pb_end.mean(-1)[m].cpu())
        acc["btn_st"].append(pb_end[..., 7][m].cpu())
        if start is not None:
            q0 = parts(start, th, bt, h0.float(), P, prices, gamma, prop=prop)
            acc["drift"].append(kl_probs(probs(q0["lg"], start.floor), q["lg"], end.floor)[m].cpu())
            acc["ent0"].append(entropy(q0["lg"], start.floor)[m].cpu())
            acc["sw0"].append(policy(q0["lg"], start.floor)[2][m].cpu())
        r, disc, vals = q["r"].cpu().numpy(), q["disc"].cpu().numpy(), q["v"].cpu().numpy()
        g, run = np.zeros_like(r), vals[:, -1]
        for t in range(T - 1, -1, -1):
            run = r[:, t] + disc[:, t] * run
            g[:, t] = run
        ok = q["valid"].cpu().numpy()
        acc["v"].append(vals[:, :-1][ok])
        acc["ret"].append(g[ok])
        n += len(picks)
    out = {"windows": n, "forecast": {}}
    var = f["true"]["f_var"][0] / max(f["true"]["f_var"][1], 1)
    for hz in HORIZONS:
        e, c, s = (a[0] / max(a[1], 1) for a in (f["true"][f"f{hz}"], f["true"][f"c{hz}"], f["shuffled"][f"f{hz}"]))
        out["forecast"][str(hz)] = {"error": round(e, 4), "copy": round(c, 4), "var": round(var, 4), "shuffled_pads": round(s, 4), "error_over_copy": round(e / max(c, 1e-9), 3),
                                    "error_over_var": round(e / max(var, 1e-9), 3), "pads_explain": round(1 - e / max(s, 1e-9), 4)}
    out["hindsight"] = {"drawn_pads": back["true"][2], "policy_alone_nats": round(back["true"][1] / max(back["true"][2], 1), 4),
                        "later_frame_tells": round((back["true"][1] - back["true"][0]) / max(back["true"][2], 1), 4),
                        "another_decisions_frame_tells": round((back["shuffled"][1] - back["shuffled"][0]) / max(back["shuffled"][2], 1), 4)}
    out["outcomes"] = {k: {"pairs": told["true"][k][2], "nats": round(told["true"][k][0] / max(told["true"][k][2], 1), 5), "base_rate_nats": round(told["true"][k][1] / max(told["true"][k][2], 1), 5),
                           "shuffled_pads_nats": round(told["shuffled"][k][0] / max(told["shuffled"][k][2], 1), 5),
                           "pads_explain": round(1 - told["true"][k][0] / max(told["shuffled"][k][0], 1e-9), 4)} for k in OUTCOMES}
    cat = {k: torch.cat(v) for k, v in acc.items() if v and torch.is_tensor(v[0])}
    out["policy"] = {"decisions": len(cat["taped"]), "kl_from_taped": round(float(cat["taped"].mean()), 5), "kl_from_taped_p95": round(float(cat["taped"].quantile(0.95)), 5),
                     "stick_entropy": round(float(cat["ent"].mean()), 4), "switch": round(float(cat["sw"].mean()), 4),
                     "btn_mean": round(float(cat["btn_m"].mean()), 4), "btn_START": round(float(cat["btn_st"].mean()), 4)}
    if start is not None:
        out["policy"] |= {"kl_from_start": round(float(cat["drift"].mean()), 5), "kl_from_start_p95": round(float(cat["drift"].quantile(0.95)), 5),
                          "start_stick_entropy": round(float(cat["ent0"].mean()), 4), "start_switch": round(float(cat["sw0"].mean()), 4)}
    v, ret = np.concatenate(acc["v"]), np.concatenate(acc["ret"])
    out["critic"] = {"rows": len(v), "corr": round(float(np.corrcoef(v, ret)[0, 1]), 4) if len(v) > 1 and np.ptp(v) > 0 and np.ptp(ret) > 0 else None, "v_mean": round(float(v.mean()), 4),
                     "return_mean": round(float(ret.mean()), 4)}
    if acc["act_acc"]:
        out["world_model"] = {"act_contrast_acc4": round(float(np.mean(acc["act_acc"])), 4), "rc_loss": round(float(np.mean(acc["rc_loss"])), 5)}
    return out


def main():
    ap = argparse.ArgumentParser(description="what a training run changed in One, read on tapes (evaluation only): how far each part's weights moved from --start; the policy's "
                                             "distance from the start policy and from the policy that played the tape, in nats per decision; the critic against the return that followed; "
                                             "the forecast's error on the frames 1 to 16 ticks ahead beside repeating the last frame (copy), the mean frame (var) and its own forecast "
                                             "with another anchor's pads (shuffled); what it says of hurt, counters and death in those ticks, beside the base rate and "
                                             "beside another anchor's pads; and what a later frame tells hindsight about the drawn pad, beside another decision's frame")
    ap.add_argument("--end", required=True)
    ap.add_argument("--start", default="", help="the checkpoint the run started from")
    ap.add_argument("--tapes", nargs="+", required=True, help="tape folders; for a claim about what was learned, tapes the run did not train on")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device(a.device)
    end, state, _ = load_net(a.end, dev)
    start = load_net(a.start, dev)[0] if a.start else None
    prices = priced(state.get("prices", PRICES))
    out = {"end": a.end, "start": a.start, "updates": state.get("updates", state.get("rl_updates", 0)), "tapes": a.tapes, "prices": prices}
    out |= read(end, [Tape(p) for p in a.tapes], dev, start, a.batches, prices=prices, seed=a.seed)
    if start is not None:
        out["weights_moved"] = moved(start, end)
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
