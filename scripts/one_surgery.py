import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import (
    HORIZONS, OUTCOMES, PARTS, STREAMS, Tape, TwoHot, effective_rank, entropy, forced, forecast_loss,
    kl_probs, load_net, parts, pick_windows, policy, priced, probs, read_window, stack_windows, unroll, window_action,
)

PRICES = dict(objective=50.0, progress=0.0, hurt=0.1, death=0.5, place=0.5, pref=0.0)


def moved(a, b):
    a, b = a.state_dict(), b.state_dict()
    out = {}
    for name, pre in PARTS.items():
        keys = [k for k in b if k.startswith(pre) and k in a and a[k].shape == b[k].shape]
        num = sum(float((b[k].float() - a[k].float()).square().sum()) for k in keys)
        den = sum(float(a[k].float().square().sum()) for k in keys)
        out[name] = round((num / max(den, 1e-12)) ** 0.5, 6) if keys else None
    return out


def _dormancy(act_abs_mean, tau=0.025):
    return float((act_abs_mean < tau * act_abs_mean.mean().clamp(min=1e-8)).float().mean())


@torch.no_grad()
def read(end, tapes, dev, start=None, batches=16, B=8, T=192, P=448, prices=PRICES, gamma=None, seed=0):
    th, rng = TwoHot().to(dev), np.random.default_rng(seed)
    f = {arm: {k: [0.0, 0] for k in ("f_var",) + tuple(f"{c}{h}" for c in "fc" for h in HORIZONS)} for arm in ("true", "shuffled")}
    back = {arm: [0.0, 0.0, 0] for arm in f}
    told = {arm: {k: [0.0, 0.0, 0] for k in OUTCOMES} for arm in f}
    acc = {k: [] for k in ("taped", "drift", "ent", "ent0", "sw", "sw0", "btn_m", "btn_max", "v", "ret", "act_acc", "rr_loss", "sp_loss", "sp_mi", "wm_q_loss")}
    v_by_s = {k: [] for k in STREAMS}
    h_chunks, pi_hids, v_hids = [], [], {k: [] for k in STREAMS}
    response_delta = []
    intent_delta = []
    choice_count = supported_adjustments = 0
    n = 0
    for i in range(batches):
        picks = pick_windows(tapes, rng, B, T, P)
        if picks is None:
            break
        bt = {k: torch.as_tensor(x).to(dev) for k, x in stack_windows([read_window(*p, T, P) for p in picks]).items()}
        bt["fresh"] = bt["fresh"] & ~forced(bt["mu"][..., -1].float())
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            h, views, prop, sp = unroll(end, bt, P, views=True, return_prop=True, return_spatial=True)
            h_chunks.append(h[:, P:P + T:4].float().reshape(-1, end.d).cpu())
            q = parts(end, th, bt, h.float(), P, prices, gamma, prop=prop, spatial=sp, return_hids=True)
            now = slice(P, P + T)
            valid = q["valid"] & q["f"]
            sp_now = None if sp is None else tuple(x[:, now] if x is not None else None for x in sp)
            if "plan_shift" in bt:
                supported_adjustments += int((valid & bt["plan_shift"][:, now, -1].isfinite()).sum())
            if end.intent_gain is not None and "intent" in bt:
                choice_count += int((valid & (bt["intent_p"][:, now] > 0)).sum())
                selected = bt["intent"][:, now, 1].long()
                active = valid & (selected > 0)
                if active.any():
                    stay = window_action(end, {k: v for k, v in bt.items() if k != "intent"}, P, h[:, now], prop[:, now], sp_now)
                    commands = (selected[active] - 1)[:, None]
                    picked = policy(q["lg"][active], end.floor, end.stick_n)[0].gather(1, commands)
                    prior = policy(stay[active], end.floor, end.stick_n)[0].gather(1, commands)
                    intent_delta.append((picked - prior).cpu())
            if "motion_response" in bt:
                sensed = bt["motion_response"][:, P:P + T]
                observed = sensed.isfinite() & q["valid"] & q["f"]
                if observed.any():
                    blind = window_action(end, bt, P, h[:, P:P + T], prop[:, P:P + T], sp_now, feedback=False)
                    previous = bt["pad"][:, P - 1:P + T - 1, :1].long()
                    p = policy(q["lg"], end.floor, end.stick_n)[0].gather(-1, previous)
                    p0 = policy(blind, end.floor, end.stick_n)[0].gather(-1, previous)
                    response_delta.append(torch.stack([sensed[observed].float(), (p - p0).squeeze(-1)[observed]]).cpu())
            pi_hids.append(q["pi_hid"].abs().mean((0, 1)).cpu())
            for sk in STREAMS:
                v_hids[sk].append(q["v_hids"][sk].abs().mean((0, 1)).cpu())
            for arm in f:
                st = forecast_loss(end, h, bt, P, gen=torch.Generator(device=dev).manual_seed(seed * 1000 + i),
                                   shuffle=arm == "shuffled", views=views, prop=prop, r_streams=q["r_streams"],
                                   v_streams=q["v"], spatial=sp)[1]
                if arm == "true":
                    for dk in ("act_acc", "rr_loss", "sp_loss", "sp_mi", "wm_q_loss"):
                        if dk in st:
                            acc[dk].append(st[dk])
                for k in OUTCOMES:
                    if f"o_{k}" in st:
                        n_known = st[f"o_{k}_n"]
                        told[arm][k] = [told[arm][k][0] + st[f"o_{k}"] * n_known, told[arm][k][1] + st[f"o_{k}_rate"] * n_known, told[arm][k][2] + n_known]
                for k, x in st.items():
                    if k in f[arm]:
                        f[arm][k][0] += x * st["f_pairs"]
                        f[arm][k][1] += st["f_pairs"]
                if "hind" in st:
                    back[arm] = [back[arm][0] + st["hind"] * st["hind_pairs"], back[arm][1] + st["hind_prior"] * st["hind_pairs"], back[arm][2] + st["hind_pairs"]]
            if start is not None:
                h0, sp0 = unroll(start, bt, P, return_spatial=True)
            else:
                h0, sp0 = None, None
        mu = bt["mu"][:, P:P + T].float()
        m = q["valid"] & q["f"] & torch.isfinite(mu).all(-1) & (mu[..., :end.stick_n].sum(-1) > 0)
        acc["taped"].append(kl_probs(mu.nan_to_num(0.5), q["lg"], end.floor, end.stick_n)[m & ~forced(mu[..., -1])].cpu())
        acc["ent"].append(entropy(q["lg"], end.floor, end.stick_n)[m].cpu())
        _, pb_end, sw_end = policy(q["lg"], end.floor, end.stick_n)
        acc["sw"].append(sw_end[m].cpu())
        acc["btn_m"].append(pb_end.mean(-1)[m].cpu())
        acc["btn_max"].append(pb_end.max(-1).values[m].cpu())
        if start is not None:
            q0 = parts(start, th, bt, h0.float(), P, prices, gamma, prop=prop, spatial=sp0)
            acc["drift"].append(kl_probs(probs(q0["lg"], start.floor, start.stick_n), q["lg"], end.floor, end.stick_n)[m].cpu())
            acc["ent0"].append(entropy(q0["lg"], start.floor, start.stick_n)[m].cpu())
            acc["sw0"].append(policy(q0["lg"], start.floor, start.stick_n)[2][m].cpu())
        r, disc, vals = q["r"].cpu().numpy(), q["disc"].cpu().numpy(), q["v_scalar"].cpu().numpy()
        g, run = np.zeros_like(r), vals[:, -1]
        for t in range(T - 1, -1, -1):
            run = r[:, t] + disc[:, t] * run
            g[:, t] = run
        ok = q["valid"].cpu().numpy()
        acc["v"].append(vals[:, :-1][ok])
        acc["ret"].append(g[ok])
        for sk in STREAMS:
            v_by_s[sk].append(q["v"][sk][:, :-1].mean(-1).cpu().numpy()[ok])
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
                     "btn_mean": round(float(cat["btn_m"].mean()), 4), "btn_max": round(float(cat["btn_max"].mean()), 4)}
    out["policy"]["recorded_search_adjustments"] = supported_adjustments
    if end.intent_gain is not None:
        delta = torch.cat(intent_delta) if intent_delta else torch.empty(0)
        out["policy"]["intention"] = {"observed_choices": choice_count, "active_ticks": delta.numel(),
                                     "alternative_probability_delta": float(delta.mean()) if delta.numel() else None}
    if response_delta:
        response, delta = torch.cat(response_delta, 1)
        low = response <= response.median()
        out["policy"]["movement_feedback"] = {"observations": len(response), "median_response": float(response.median()),
            "repeat_probability_delta_low": float(delta[low].mean()), "repeat_probability_delta_high": float(delta[~low].mean()) if (~low).any() else None}
    if start is not None:
        out["policy"] |= {"kl_from_start": round(float(cat["drift"].mean()), 5), "kl_from_start_p95": round(float(cat["drift"].quantile(0.95)), 5),
                          "start_stick_entropy": round(float(cat["ent0"].mean()), 4), "start_switch": round(float(cat["sw0"].mean()), 4)}
    v, ret = np.concatenate(acc["v"]), np.concatenate(acc["ret"])
    out["critic"] = {
        "rows": len(v), "corr": round(float(np.corrcoef(v, ret)[0, 1]), 4) if len(v) > 1 and np.ptp(v) > 0 and np.ptp(ret) > 0 else None,
        "v_mean": round(float(v.mean()), 4), "v_neg_frac": round(float((v < 0).mean()), 4), "return_mean": round(float(ret.mean()), 4),
    } | {f"v_{sk}_mean": round(float(np.concatenate(v_by_s[sk]).mean()), 4) for sk in STREAMS}
    if acc["act_acc"]:
        out["world_model"] = {"act_contrast_acc4": round(float(np.mean(acc["act_acc"])), 4), "rr_loss": round(float(np.mean(acc["rr_loss"])), 5) if acc["rr_loss"] else 0.0}
        if acc["sp_loss"]:
            out["world_model"] |= {"sp_loss": round(float(np.mean(acc["sp_loss"])), 4), "sp_mi": round(float(np.mean(acc["sp_mi"])), 4)}
        if acc["wm_q_loss"]:
            out["world_model"]["wm_q_loss"] = round(float(np.mean(acc["wm_q_loss"])), 4)
    out["modules"] = {k: bool(end.cfg.get(k, False)) for k in ("spatial", "quasimetric", "pref_ens", "search", "agency")}
    # Plasticity & rank health diagnostics
    h_all = torch.cat(h_chunks, 0)
    h_c = h_all - h_all.mean(0)
    roll_l2 = float(torch.cat([p.detach().float().flatten() for k, p in end.named_parameters() if k.startswith("roll.")]).norm())
    out["plasticity"] = {
        "h_erank": round(effective_rank(h_c, 2), 2),
        "v_fc2_erank": {k: round(effective_rank(getattr(end, f"v_{k}").fc2.weight, 2), 2) for k in STREAMS},
        "v_hid_dorm_025": {k: round(_dormancy(torch.stack(v_hids[k]).mean(0), 0.025), 4) for k in STREAMS},
        "pi_hid_dorm_025": round(_dormancy(torch.stack(pi_hids).mean(0), 0.025), 4),
        "roll_l2": round(roll_l2, 2),
        "duals": {k: round(float(getattr(end.dual, k)), 4) for k in ("eta", "alpha_s", "alpha_b", "alpha_sw", "alpha_ref", "beta_ent", "beta_btn")},
    }
    return out


def main():
    ap = argparse.ArgumentParser(description="One-v6 surgery & plasticity read on tapes (evaluation only)")
    ap.add_argument("--end", required=True)
    ap.add_argument("--start", default="")
    ap.add_argument("--tapes", nargs="+", required=True)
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
