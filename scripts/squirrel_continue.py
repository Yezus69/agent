import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.squirrel import BACK, BURN, Stores, load
from squirrel import CLEAN
from squirrel_signal import choices


def mixed(agent, rng):
    k = round(agent.B * agent.old)
    refs = [agent.stores.pick(rng, agent.T, focus=0.5, back=BACK) for _ in range(k)]
    rows = [agent.stores.seq(*ref, agent.T) for ref in refs]
    old = tuple(np.stack([row[j] for row in rows]) for j in range(6))
    live = agent.replay.sample(rng, agent.B - k, agent.T, focus=0.5, back=BACK)
    ref = [["store", agent.stores.items[j]["store"], s, i] for j, s, i in refs]
    ref += [["live", int(s), int(i)] for s, i in zip(*agent.replay.last_sample)]
    return tuple(np.concatenate([a, b]) for a, b in zip(old, live)), ref


def run(a):
    out = Path(a.run)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.cuda.set_device(torch.device(a.device))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    parent = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = parent["cfg"]
    replay_path = Path(a.ckpt).with_name(Path(a.ckpt).stem + "_replay.npz")
    if not replay_path.exists():
        replay_path = Path(parent["replay_reference"])
    agent = load(a.ckpt, cfg["n"], a.device, replay=True, imagine_hold=a.arm != "legacy", shuffle=a.arm == "shuffled")
    if agent.replay.t != parent["replay_t"] or not agent.replay.ready(agent.T):
        raise RuntimeError("continuation lost its live experience")
    stores = [str(Path("/home/yezus/agent") / x["store"]) for x in json.load(open(CLEAN))["clean"]]
    agent.stores = Stores(stores, a.labels, log=lambda s: open(out / "stores.jsonl", "a").write(s + "\n"), focus=0.5)
    if agent.shuffle:
        agent.prefill()
        rng = np.random.default_rng(481)
        rp = agent.replay
        rows = rng.integers(max(0, rp.t - rp.c), rp.t - 1500, 65536) % rp.c
        bodies = rng.integers(rp.n, size=len(rows))
        agent.pool[0][:len(rows)] = torch.as_tensor(rp.r[rows, bodies], device=agent.dev)
        agent.gpool[0][:len(rows)] = torch.as_tensor(rp.G[rows, bodies], device=agent.dev)
    rng = np.random.default_rng(a.seed)
    fixed, refs = mixed(agent, rng)
    start = agent.updates
    trace = {"parent": a.ckpt, "arm": a.arm, "parent_updates": start, "replay_t": agent.replay.t,
             "config": agent.state()["cfg"], "optimizer_lrs": {k: o.param_groups[0]["lr"] for k, o in agent.opt.items()},
             "refs": refs, "frame_sha256": hashlib.sha256(fixed[0].tobytes()).hexdigest(),
             "prior_pads": fixed[1][:, BURN].tolist(), "executed_next_pads": fixed[1][:, BURN + 1].tolist(),
             "rewards": fixed[2].tolist(), "returns": np.nan_to_num(fixed[4]).tolist(),
             "first": fixed[3].tolist(), "held": fixed[5].tolist(), "before": choices(agent, fixed)}
    layers, handles = {}, []
    for name, module in (("encoder", agent.enc), ("action_input", agent.rssm.inp_a), ("recurrent", agent.rssm.gru), ("actor", agent.actor), ("critic", agent.critic)):
        def hook(mod, args, value, name=name):
            if name not in layers:
                v = value.detach().float()
                layers[name] = {"std": float(v.std()), "rms": float(v.square().mean().sqrt()), "finite": bool(torch.isfinite(v).all())}
        handles.append(module.register_forward_hook(hook))
    torch.manual_seed(a.seed)
    t0 = time.monotonic()
    (out / "trace.json").write_text(json.dumps(trace))
    for u in range(a.updates):
        if time.monotonic() - t0 > a.max_seconds or (out / "STOP").exists():
            break
        batch, ref = (fixed, refs) if u == 0 else mixed(agent, rng)
        stats = agent.train_step(batch, log=True)
        if not all(np.isfinite(v) for v in stats.values()):
            raise RuntimeError("nonfinite full-network update")
        if u == 0:
            trace["first_update"] = stats
            trace["after_one"] = choices(agent, fixed)
            trace["layers"] = layers
            trace["gradients"] = {name: {"norm": float(p.grad.float().norm()), "finite": bool(torch.isfinite(p.grad).all())} for name, p in agent.named_parameters() if p.grad is not None}
            for h in handles:
                h.remove()
            (out / "trace.json").write_text(json.dumps(trace))
        if (u + 1) % 10 == 0 or u == 0:
            row = {"updates": agent.updates, "elapsed_s": time.monotonic() - t0, **stats}
            with open(out / "updates.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
        if u + 1 == a.updates // 2:
            agent.save(out / "middle.pt", replay_reference=replay_path)
    agent.save(out / "learner.pt", replay_reference=replay_path)
    trace |= {"after": choices(agent, fixed), "end_updates": agent.updates, "elapsed_s": time.monotonic() - t0}
    (out / "trace.json").write_text(json.dumps(trace))
    (out / "replay_source.json").write_text(json.dumps({"path": str(replay_path), "t": agent.replay.t, "unchanged": True}))
    print(json.dumps({"completed_updates": agent.updates - start, "replay_t": agent.replay.t, "elapsed_s": time.monotonic() - t0}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--arm", choices=("corrected", "legacy", "shuffled"), required=True)
    ap.add_argument("--updates", type=int, default=200)
    ap.add_argument("--max-seconds", type=float, default=240)
    ap.add_argument("--seed", type=int, default=541029)
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card>")
    run(ap.parse_args())
