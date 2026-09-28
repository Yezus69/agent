import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from couch.agent.hindsight import Episodes, Planned, collate, extract, losses
from couch.agent.policy import Policy


def toward(s, vec, on):
    cell = s.argmax(-1)
    sx, sy = (cell % 5 - 2).float(), (cell // 5 - 2).float()
    du, dv = vec[..., 5], vec[..., 6]
    m = torch.hypot(sx, sy)
    g = torch.hypot(du, dv)
    ok = on & (m > 0) & (g > 0.1)
    cos = (sx * du - sy * dv) / (m * g).clamp(min=1e-6)
    return float((cos[ok] > 0.7).float().mean()), float(cos[ok].mean())


def cmd_extract(a):
    from couch.agent.signals import Eyes
    from couch.agent.spot import Spot

    net = Policy.load(a.policy, "cuda")
    eyes, feet = Eyes("cuda", (240, 320), batch_size=64), Spot(a.feet)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for run in a.runs:
        for f in sorted(Path(run).glob("episodes/*.npz")):
            dst = out / f"{Path(run).name}_{f.stem}.npz"
            if dst.exists():
                continue
            t0 = time.time()
            ok = extract(f, dst, eyes, feet, net)
            print(json.dumps({"file": str(f), "ok": ok, "s": round(time.time() - t0, 1)}), flush=True)


def split(files, held):
    tr = [f for f in files if not any(h in f.name for h in held)]
    te = [f for f in files if any(h in f.name for h in held)]
    return tr, te


def evaluate(net, ep, rng, n=512, dev="cuda"):
    from couch.agent.ppo import logp

    items = [x for x in (ep.sample(rng) for _ in range(n)) if x is not None]
    dec = [ep.relabel(x, items[(j + 1 + rng.integers(len(items) - 1)) % len(items)]["track"]) for j, x in enumerate(items)]
    res = {}
    with torch.no_grad():
        for name, batch in (("real", items), ("decoy", dec)):
            nll, tw, cs, acc, w = [], [], [], [], []
            for s in range(0, len(batch), 64):
                b = collate(batch[s:s + 64], dev)
                real = collate(items[s:s + 64], dev)
                h = torch.zeros(1, b["tok"].shape[1], net.hdim, device=dev)
                st, bt, _, _ = net(b["tok"].float(), b["prev"], b["vec"], h, b["heat"])
                on = b["on"] & b["valid"]
                nll.append(float(-(logp(st, bt, b["act"]) * on).sum()))
                t1, c1 = toward(st, real["vec"], on)
                tw.append(t1)
                cs.append(c1)
                acc.append(float(((st.argmax(-1) == b["act"][..., 0]).float() * on).sum()))
                w.append(float(on.sum()))
            res[name] = {"nll": round(sum(nll) / sum(w), 4), "acc": round(sum(acc) / sum(w), 3), "toward": round(float(np.mean(tw)), 3), "cos": round(float(np.mean(cs)), 3)}
        b = collate(items, dev)
        on = b["on"] & b["valid"]
        cell = b["act"][..., 0]
        sx, sy = (cell % 5 - 2).float(), (cell // 5 - 2).float()
        m, g = torch.hypot(sx, sy), torch.hypot(b["vec"][..., 5], b["vec"][..., 6])
        ok = on & (m > 0) & (g > 0.1)
        cos = (sx * b["vec"][..., 5] - sy * b["vec"][..., 6]) / (m * g).clamp(min=1e-6)
        res["data"] = {"toward": round(float((cos[ok] > 0.7).float().mean()), 3), "cos": round(float(cos[ok].mean()), 3), "n": len(items)}
    return res


def cmd_fit(a):
    dev = "cuda"
    files = sorted(Path(a.cache).glob("*.npz"))
    tr, te = split(files, a.held.split(","))
    print(json.dumps({"train_files": len(tr), "test_files": len(te)}), flush=True)
    ept, epe = Episodes(tr), Episodes(te)
    print(json.dumps({"train_ends": len(ept.ends), "test_ends": len(epe.ends)}), flush=True)
    prior = Policy.load(a.policy, dev)
    net = (prior.grow(1) if not prior.cfg["gmap"] else Policy.load(a.policy, dev))
    prior = prior.grow(1) if not prior.cfg["gmap"] else prior
    for m in net.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    rng, rte = np.random.default_rng(a.seed), np.random.default_rng(a.seed + 1)
    log = open(Path(a.out).with_suffix(".jsonl"), "a")
    base = evaluate(net, epe, np.random.default_rng(7))
    print(json.dumps({"step": 0, "test": base}), flush=True)
    log.write(json.dumps({"step": 0, "test": base}) + "\n")
    t0 = time.time()
    for step in range(1, a.steps + 1):
        items = [x for x in (ept.sample(rng) for _ in range(a.batch)) if x is not None]
        b = collate(items, dev)
        net.train()
        loss, st = losses(net, prior, b, a.beta)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        net.eval()
        if step % a.every == 0 or step == a.steps:
            ev = evaluate(net, epe, np.random.default_rng(7))
            row = {"step": step, "min": round((time.time() - t0) / 60, 1), "train": st, "test": ev}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            net.save(a.out, hindsight={"cache": a.cache, "held": a.held, "step": step})



def planned_eval(net, ep, rng, n=512, dev="cuda"):
    from couch.agent.ppo import logp

    items = [ep.sample(rng) for _ in range(n)]
    res = {}
    with torch.no_grad():
        for name in ("real", "decoy"):
            nll, tw, w = 0.0, 0.0, 0.0
            for s in range(0, n, 64):
                b = collate(items[s:s + 64], dev)
                real = b["vec"].clone()
                if name == "decoy":
                    b["vec"], b["heat"] = b["vec"].roll(1, 1), b["heat"].roll(1, 1)
                    b["vec"][..., :5] = real[..., :5]
                h = torch.zeros(1, b["tok"].shape[1], net.hdim, device=dev)
                st, bt, _, _ = net(b["tok"].float(), b["prev"], b["vec"], h, b["heat"])
                on = b["on"] & b["valid"] & (b["vec"][..., 0] > 0)
                nll += float(-(logp(st, bt, b["act"]) * on).sum())
                cell = st.argmax(-1)
                sx, sy = (cell % 5 - 2).float(), (cell // 5 - 2).float()
                cos = (sx * real[..., 5] - sy * real[..., 6]) / (torch.hypot(sx, sy) * torch.hypot(real[..., 5], real[..., 6])).clamp(min=1e-6)
                tw += float(((cos > 0.7).float() * on).sum())
                w += float(on.sum())
            res[name] = {"nll": round(nll / w, 4), "toward": round(tw / w, 3)}
        b = collate(items, dev)
        on = b["on"] & b["valid"]
        cell = b["act"][..., 0]
        sx, sy = (cell % 5 - 2).float(), (cell // 5 - 2).float()
        cos = (sx * b["vec"][..., 5] - sy * b["vec"][..., 6]) / (torch.hypot(sx, sy) * torch.hypot(b["vec"][..., 5], b["vec"][..., 6])).clamp(min=1e-6)
        res["data"] = {"toward": round(float((cos[on & (torch.hypot(sx, sy) > 0)] > 0.7).float().mean()), 3)}
    return res


def same(net, parent, ep, rng, n=512, dev="cuda"):
    res = {}
    with torch.no_grad():
        for name, free in (("goal_free_windows", 1.0), ("goal_windows_off_ticks", 0.0)):
            worst, ticks = 0.0, 0
            for s in range(0, n, 64):
                b = collate([ep.sample(rng, free) for _ in range(64)], dev)
                B = b["tok"].shape[1]
                x = net(b["tok"].float(), b["prev"], b["vec"], torch.zeros(1, B, net.hdim, device=dev), b["heat"])
                y = parent(b["tok"].float(), b["prev"], None, torch.zeros(1, B, parent.hdim, device=dev), None)
                off = (b["vec"][..., 0] == 0) & b["valid"]
                worst = max([worst] + [float((p - q)[off].abs().max()) for p, q in zip(x[:3], y[:3])])
                ticks += int(off.sum())
            res[name] = {"max_abs": worst, "ticks": ticks}
    return res


def cmd_distill(a):
    dev = "cuda"
    files = sorted(f for c in a.cache.split(",") for f in (Path(c).glob("*.npz") if Path(c).is_dir() else Path(c).parent.glob(Path(c).name)))
    tr, te = split(files, a.held.split(","))
    ept, epe = Planned(tr), Planned(te)
    print(json.dumps({"train_ends": len(ept.ends), "test_ends": len(epe.ends)}), flush=True)
    prior = Policy.load(a.policy, dev)
    net = prior.gated()
    for m in net.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    opt = torch.optim.AdamW(net.branch.parameters(), lr=a.lr, weight_decay=1e-4)
    rng = np.random.default_rng(a.seed)
    log = open(Path(a.out).with_suffix(".jsonl"), "a")
    row = {"step": 0, "test": planned_eval(net, epe, np.random.default_rng(7)), "parent": same(net, prior, epe, np.random.default_rng(9))}
    print(json.dumps(row), flush=True)
    t0, best = time.time(), 1e9
    for step in range(1, a.steps + 1):
        b = collate([ept.sample(rng, a.free) for _ in range(a.batch)], dev)
        b["on"] = b["on"] & (b["vec"][..., 0] > 0)
        net.train()
        loss, st = losses(net, prior, b, a.beta)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        net.eval()
        if step % a.every == 0 or step == a.steps:
            row = {"step": step, "min": round((time.time() - t0) / 60, 1), "train": st, "test": planned_eval(net, epe, np.random.default_rng(7))}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + chr(10))
            log.flush()
            if row["test"]["real"]["nll"] < best:
                best = row["test"]["real"]["nll"]
                net.save(a.out, distill={"cache": a.cache, "held": a.held, "step": step, "free": a.free})
    best = Policy.load(a.out, dev)
    print(json.dumps({"best": torch.load(a.out, map_location="cpu", weights_only=False)["distill"], "parent": same(best, prior, epe, np.random.default_rng(9))}), flush=True)

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("runs", nargs="+")
    e.add_argument("--out", required=True)
    e.add_argument("--policy", default="runs/s1/r5a/policy.pt")
    e.add_argument("--feet", default="runs/s2/spot/mario_v2.pt")
    f = sub.add_parser("fit")
    f.add_argument("--cache", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--policy", default="runs/s1/r5a/policy.pt")
    f.add_argument("--held", default="c2_e2")
    f.add_argument("--steps", type=int, default=3000)
    f.add_argument("--batch", type=int, default=48)
    f.add_argument("--lr", type=float, default=3e-4)
    f.add_argument("--beta", type=float, default=1.0)
    f.add_argument("--every", type=int, default=250)
    f.add_argument("--seed", type=int, default=0)
    d = sub.add_parser("distill")
    d.add_argument("--cache", required=True, help="comma-separated cache dirs or globs")
    d.add_argument("--out", required=True)
    d.add_argument("--policy", default="runs/s1/r5a/policy.pt")
    d.add_argument("--held", default="e2")
    d.add_argument("--steps", type=int, default=2000)
    d.add_argument("--batch", type=int, default=48)
    d.add_argument("--lr", type=float, default=3e-4)
    d.add_argument("--beta", type=float, default=1.0)
    d.add_argument("--every", type=int, default=250)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--free", type=float, default=0.5, help="share of goal-free windows from anywhere (KL to the parent keeps its skills)")
    a = p.parse_args()
    {"extract": cmd_extract, "fit": cmd_fit, "distill": cmd_distill}[a.cmd](a)


if __name__ == "__main__":
    main()
