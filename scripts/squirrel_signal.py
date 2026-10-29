import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.squirrel import Stores, load, onehot, policy, tokens
from squirrel import CLEAN


@torch.no_grad()
def measure(agent, stores, seed=31029, batches=8):
    rng = np.random.default_rng(seed)
    rows, sources = [], []
    with torch.random.fork_rng(devices=[agent.dev]):
        torch.manual_seed(seed)
        for batch in range(batches):
            refs = [stores.pick(rng, 64, held=True, focus=0.0) for _ in range(16)]
            data = [stores.seq(*ref, 64) for ref in refs]
            x, a, _, f = [torch.as_tensor(np.stack([d[k] for d in data]), device=agent.dev) for k in range(4)]
            A = onehot(a)
            with agent.amp():
                h, z, _, _ = agent.observe_seq(x, A, f)
            t0 = 16
            for k in (8, 20):
                ok = ~f[:, t0 + 1:t0 + k + 1].any(1)
                acts = A[:, t0 + 1:t0 + k + 1]
                candidates = torch.stack([acts] + [acts[torch.randperm(len(acts), device=agent.dev)] for _ in range(4)])
                hh, zz = h[:, t0].repeat(5, 1), z[:, t0].repeat(5, 1)
                for step in range(k):
                    with agent.amp():
                        hh = agent.rssm.step(hh, zz, candidates[:, :, step].flatten(0, 1))
                        p = agent.rssm.prior(hh)
                        u = torch.rand(len(acts), agent.rssm.stoch, 1, device=agent.dev).repeat(5, 1, 1)
                        zz = agent.rssm.sample(p, u)
                with agent.amp():
                    pred = agent.dec(torch.cat([hh, zz], -1)).float().reshape(5, len(acts), *x.shape[-3:])
                for name, target in (("future", tokens(x[:, t0 + k])), ("clamped", tokens(x[:, t0]))):
                    err = (pred - target[None]).square().mean((-3, -2, -1))[:, ok]
                    ties = (err == err.min(0).values[None]).float()
                    for j in range(err.shape[1]):
                        rows.append({"batch": batch, "horizon": k, "target": name, "real": float(err[0, j]), "swapped": float(err[1:, j].mean()),
                                     "rank": float(((err[0, j] < err[1:, j]).float() + 0.5 * (err[0, j] == err[1:, j])).mean()),
                                     "top1": float(ties[0, j] / ties[:, j].sum())})
                copy = (tokens(x[:, t0]) - tokens(x[:, t0 + k])).square().mean((-3, -2, -1))[ok]
                sources.append({"batch": batch, "horizon": k, "refs": [[stores.items[j]["store"], s, i] for j, s, i in refs], "copy_mse": float(copy.mean())})
    summary = {}
    for k in (8, 20):
        summary[k] = {}
        for target in ("future", "clamped"):
            rr = [r for r in rows if r["horizon"] == k and r["target"] == target]
            summary[k][target] = {key: float(np.mean([r[key] for r in rr])) for key in ("real", "swapped", "rank", "top1")}
            summary[k][target]["n"] = len(rr)
    return {"summary": summary, "rows": rows, "sources": sources}


@torch.no_grad()
def choices(agent, batch):
    x, a, _, f = batch[:4]
    with torch.random.fork_rng(devices=[agent.dev]):
        torch.manual_seed(18839)
        with agent.amp():
            h, z, _, _ = agent.observe_seq(torch.as_tensor(x, device=agent.dev), onehot(torch.as_tensor(a, device=agent.dev)), torch.as_tensor(f, device=agent.dev))
            feat = torch.cat([h[:, 16], z[:, 16]], -1)
            p, b = policy(agent.actor(feat, torch.zeros_like(feat), torch.zeros(len(feat), device=agent.dev)))
    return {"stick": p.float().cpu().tolist(), "buttons": b.float().cpu().tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--mode", choices=("visual", "legacy", "visual_shuffled"), required=True)
    ap.add_argument("--updates", type=int, default=200)
    ap.add_argument("--max-seconds", type=float, default=300)
    ap.add_argument("--labels", required=True)
    a = ap.parse_args()
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.cuda.set_device(torch.device(a.device))
    torch.backends.cuda.matmul.allow_tf32 = True
    agent = load(a.ckpt, 1, a.device, learn=True, replay=False, cap=128, batch=16, contrast_mode=a.mode, beta=0.01, goal_p=0, sil=0.05, plan=1)
    stores = [str(Path("/home/yezus/agent") / x["store"]) for x in json.load(open(CLEAN))["clean"]]
    agent.stores = Stores(stores, a.labels, log=lambda s: open(run / "stores.jsonl", "a").write(s + "\n"), focus=0.5)
    rng = np.random.default_rng(18839)
    refs = [agent.stores.pick(rng, agent.T, focus=0.5) for _ in range(agent.B)]
    data = [agent.stores.seq(*ref, agent.T) for ref in refs]
    fixed = tuple(np.stack([d[k] for d in data]) for k in range(6))
    before = measure(agent, agent.stores)
    (run / "before.json").write_text(json.dumps(before))
    trace = {"source": a.ckpt, "mode": a.mode, "refs": [[agent.stores.items[j]["store"], s, i] for j, s, i in refs],
             "previous_pad": fixed[1][:, 16].tolist(), "executed_next_pad": fixed[1][:, 17].tolist(), "outcomes": fixed[2].tolist(),
             "returns": np.where(np.isfinite(fixed[4]), fixed[4], 0).tolist(), "before": choices(agent, fixed), "start_updates": agent.updates}
    torch.manual_seed(18839)
    start, updates = time.monotonic(), 0
    for u in range(a.updates):
        if (run / "STOP").exists() or time.monotonic() - start >= a.max_seconds:
            break
        batch = fixed if u == 0 else agent.stores.sample(rng, agent.B, agent.T)
        stats = agent.train_step(batch, log=True)
        if not all(np.isfinite(v) for v in stats.values()):
            raise RuntimeError("nonfinite full-system update")
        updates += 1
        if u == 0:
            trace["first_update"] = stats
            trace["after_one"] = choices(agent, fixed)
            (run / "trace.json").write_text(json.dumps(trace))
        if updates % 10 == 0 or updates == 1:
            row = {"updates": updates, "seconds": time.monotonic() - start, **stats}
            with open(run / "train.jsonl", "a") as out:
                out.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
        if updates == a.updates // 2:
            agent.save(run / "middle.pt")
    agent.save(run / "learner.pt")
    trace |= {"after": choices(agent, fixed), "end_updates": agent.updates, "updates": updates, "seconds": time.monotonic() - start}
    (run / "trace.json").write_text(json.dumps(trace))
    after = measure(agent, agent.stores)
    (run / "after.json").write_text(json.dumps(after))
    print(json.dumps({"updates": updates, "before": before["summary"], "after": after["summary"]}), flush=True)


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card>")
    main()
