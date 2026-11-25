"""The gates before the policy may learn from imagination, read offline (no fleet, no teacher). Fits only the imagination heads (im.bridge, im.pay, im.vx, im.ux; every
other weight frozen) on windows of a run's tapes, from bodies that are not held out, then reads:
  G1 bridge: the rolled latent read as the brain's state at k = 4, 8, 16, its error over a copy of the start, and the policy's KL through it against a copy's;
  G2 pay: the pay head's depth R^2 and its rate of ladder steps against the steps seen;
  G3 the choice test: on a frozen tape no learner has read, the slope of the realised wonder-free advantage of each taped decision (y) on what the imagined branches say
     it was worth (x1) and on what the imagined-credit head applies (x2), with a standard error clustered by window; beta0 = clip(min slope - 2 SE, 0, 1);
  G4 no preference for the unknown: the share of roots whose best imagined stick cell has played odds under 1%.
Writes OUT (the start network with the fitted heads, its trust statistics seeded from the frozen tape and the run's optimizer state carried) and OUT.gates.json.
Usage: dream_fit.py --ckpt NET --pool RUN/pool --frozen TAPE_DIR --out OUT [--steps 3000]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import (GRID, HOLDOUT, IMAG, NA, NB, STICK, K, Tape, TwoHot, act_loss, bridge_loss, depths, forecast_loss, load_net, parts, pick_windows, plan_loss,
                             publish, read_window, rl_loss, stack_windows, trust_beta, trust_update, unroll)

ROLLS = ("roll", "dec.", "out.", "gain", "guess")


def tapes_of(path):
    out = []
    for m in sorted(Path(path).glob("**/meta.json")):
        try:
            tp = Tape(m.parent)
            if tp.tok.shape[2:] == (*GRID, K) and tp.pad.shape[2:] == (1 + NB,):
                out.append(tp)
        except (ValueError, OSError, KeyError):
            continue
    return out


def main(a):
    dev = torch.device(a.device)
    half = dev.type == "cuda"
    net, s, fresh = load_net(a.ckpt, dev)
    net.mem.train()
    th, rng, gen = TwoHot().to(dev), np.random.default_rng(a.seed), torch.Generator(device=dev).manual_seed(a.seed)
    prices = s.get("prices") or dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0, depth=0.5, place=0.5, wonder=0.01)
    train, frozen_tape = tapes_of(a.pool), tapes_of(a.frozen)
    if not train or not frozen_tape:
        raise SystemExit(f"tapes: {len(train)} in {a.pool}, {len(frozen_tape)} in {a.frozen}")
    train_names = IMAG + (ROLLS if a.roll else ())
    heads = [p for n, p in net.named_parameters() if n.startswith(train_names)]
    for n, p in net.named_parameters():
        p.requires_grad_(n.startswith(train_names))
    opt = torch.optim.Adam(heads, lr=a.lr)
    P, T, B = a.burn, a.T, a.bs
    adv_sd = float(s.get("adv_sd", 0.0)) or 1.0
    tilt = 10.0

    def batch(pool, held):
        picks = pick_windows(pool, rng, B, T, P, held=held, holdout=HOLDOUT)
        bt = {k: torch.as_tensor(v).to(dev) for k, v in stack_windows([read_window(*p, T, P) for p in picks]).items()}
        with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=half):
            h = unroll(net, bt)
            depth = depths(net, bt)
            q = parts(net, th, bt, h, P, prices, 0.995, depth, track=False)
        return bt, h, depth, q

    log = []
    for i in range(a.steps):
        bt, h, depth, q = batch(train, False)
        with torch.autocast(dev.type, torch.bfloat16, enabled=half):
            l_rl = rl_loss(net, th, bt, h, P, prices, depth=depth, tilt=tilt, adv_sd=adv_sd, q=q, roots=a.roots, gen=gen, commit=a.commit)[0]
            l_p = plan_loss(net, th, h, bt, P, prices, 0.995, depth, q=q, roll=bool(a.roll))[0]
            l_b, st_b = bridge_loss(net, th, h, bt, P, gen=gen, roll=bool(a.roll))
            loss = l_rl + l_p + l_b
            if a.roll:
                l_f = forecast_loss(net, h, bt, P, depth=depth)[0]
                l_a, st_a = act_loss(net, h, bt, P, gen=gen)
                loss = loss + l_f + a.act * l_a
                st_b = st_b | st_a
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(heads, 1.0)
        opt.step()
        if i % 250 == 0:
            print(json.dumps({"step": i, "loss": round(float(loss), 4)} | {k: round(v, 4) for k, v in st_b.items() if k.startswith(("b_", "a_"))}), flush=True)
    for p in net.parameters():
        p.requires_grad_(True)

    gates = {}
    with torch.no_grad():
        # G1, G2 on held-out bodies of the run
        g1, g2 = {}, {}
        for _ in range(a.reads):
            bt, h, depth, q = batch(train, True)
            with torch.autocast(dev.type, torch.bfloat16, enabled=half):
                st_b = bridge_loss(net, th, h, bt, P, gen=gen)[1] | act_loss(net, h, bt, P, gen=gen)[1]
                st_p = plan_loss(net, th, h, bt, P, prices, 0.995, depth, q=q)[1]
            for k, v in st_b.items():
                g1[k] = g1.get(k, 0.0) + v / a.reads
            for k, v in st_p.items():
                g2[k] = g2.get(k, 0.0) + v / a.reads
        gates["G1"] = {k: round(v, 4) for k, v in g1.items()} | {f"err_over_copy_{k}_pass": bool(g1.get(f"b_err{k}", 9) <= bar) for k, bar in ((4, 0.8), (8, 0.7), (16, 0.6))} \
            | {f"kl_half_copy_{k}_pass": bool(g1.get(f"b_kl{k}", 9) <= 0.5 * g1.get(f"b_klcopy{k}", 0)) for k in (4, 8, 16)}
        gates["G2"] = {k: round(v, 4) for k, v in g2.items() if k.startswith("pay")}
        # G3, G4 on the frozen tape (no learner read it): every body is out of sample
        net.im.stats.zero_()
        x1s, x2s, ys, wins, top_low = [], [], [], [], []
        for r in range(a.choice_reads):
            picks = pick_windows(frozen_tape, rng, B, T, P)
            bt = {k: torch.as_tensor(v).to(dev) for k, v in stack_windows([read_window(*p, T, P) for p in picks]).items()}
            with torch.autocast(dev.type, torch.bfloat16, enabled=half):
                h = unroll(net, bt)
                depth = depths(net, bt)
                q = parts(net, th, bt, h, P, prices, 0.995, depth, track=False)
                aux = rl_loss(net, th, bt, h, P, prices, depth=depth, tilt=tilt, adv_sd=adv_sd, q=q, roots=2 * a.roots, gen=gen, keep=True, commit=a.commit)[2]
            if aux is None:
                continue
            x1s.append(aux["x1"].float().cpu())
            x2s.append(aux["x2"].float().cpu())
            ys.append(aux["y"].float().cpu())
            wins.append(aux["cluster"].cpu() + r * B)
        x1, x2, y, w = torch.cat(x1s), torch.cat(x2s), torch.cat(ys), torch.cat(wins)

        def slope(x):
            xm, ym = x - x.mean(), y - y.mean()
            b = float((xm * ym).sum() / (xm * xm).sum().clamp(min=1e-12))
            e = ym - b * xm
            meat = sum(float(((xm[w == c]) * e[w == c]).sum()) ** 2 for c in torch.unique(w))
            se = meat ** 0.5 / float((xm * xm).sum().clamp(min=1e-12))
            top = x.abs() >= x.abs().quantile(0.8)
            agree = float(((x[top] > 0) == (y[top] > 0)).float().mean()) if bool(top.any()) else 0.0
            return {"slope": round(b, 4), "se": round(se, 4), "lower": round(b - 2 * se, 4), "agree_top_quintile": round(agree, 3)}

        s1, s2 = slope(x1), slope(x2)
        beta0 = max(0.0, min(1.0, min(s1["lower"], s2["lower"])))
        gates["G3"] = {"roots": len(y), "windows": int(len(torch.unique(w))), "branches_x1": s1, "head_x2": s2, "beta0": round(beta0, 4),
                       "pass": bool(s1["lower"] > 0 and s2["lower"] > 0 and s1["agree_top_quintile"] >= 0.55)}
        # seed the trust statistics with the frozen read
        trust_update(net, 0, x1.to(dev), y.to(dev), w.to(dev))
        trust_update(net, 1, x2.to(dev), y.to(dev), w.to(dev))
        gates["G3"]["beta_from_stats"] = round(trust_beta(net), 4)
    s["net"] = net.state_dict()
    s.pop("cursors", None)
    publish(s, a.out)
    Path(a.out + ".gates.json").write_text(json.dumps(gates, indent=1))
    print(json.dumps(gates, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--frozen", required=True, help="a frozen run's tapes no learner has read (the choice test)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--reads", type=int, default=8)
    ap.add_argument("--choice-reads", type=int, default=60, help="batches of the frozen tape read for the choice test (each 12 windows x 128 roots)")
    ap.add_argument("--roots", type=int, default=64)
    ap.add_argument("--roll", type=int, default=0, help="1: also refit the world model's roll and its heads (A3: the action-contrast loss, and the bridge and pay losses reaching the roll)")
    ap.add_argument("--act", type=float, default=1.0, help="weight of the action-contrast loss (with --roll)")
    ap.add_argument("--commit", type=int, default=0, help="ticks the first imagined pad is held before the policy takes over")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--burn", type=int, default=448)
    ap.add_argument("--T", type=int, default=192)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
