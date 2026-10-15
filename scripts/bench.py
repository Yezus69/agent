import argparse
import copy
import json
import time

import torch

from couch.agent.learn import Learner
from couch.agent.novelty import Novelty
from couch.agent.policy import Policy
from couch.agent.replay import Replay
from couch.perception.encoder import Eyes

p = argparse.ArgumentParser(description="the learner on a saved replay ring, no game and no System 2: trains any variant on the fixed credited data and reports the explore actor's log-probability of the logged pad on ticks System 2 credited a loss (fall), a gain (crossing) and nothing")
p.add_argument("--run", required=True, help="run directory with frames.npy and novelty.pt")
p.add_argument("--ck", required=True, help="directory with policy.pt and replay.pt")
p.add_argument("--envs", type=int, default=24)
p.add_argument("--cap", type=int, default=24000)
p.add_argument("--updates", type=int, default=1000)
p.add_argument("--every", type=int, default=500)
p.add_argument("--unlike", default="3", help="comma-separated caps of the push-down on judged losses, one bench per value")
p.add_argument("--batches", type=int, default=24, help="batches per measurement")
args = p.parse_args()
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = torch.backends.cudnn.benchmark = True
net = Policy.load(f"{args.ck}/policy.pt", "cuda")
ck = torch.load(f"{args.ck}/policy.pt", map_location="cpu", weights_only=False)
replay = Replay(args.envs, args.cap, net.factors, net.grid, net.cfg["k"], net.d, net.cfg["hid"], frames=f"{args.run}/frames.npy", to="cuda:1", tokens=net.tokens)
refill = replay.load(f"{args.ck}/replay.pt")
t0 = time.time()
if refill:
    print("refill ticks/s", round(replay.refill(Eyes("cuda", tuple(16 * g for g in net.grid), batch_size=args.envs), net), 1), "head", replay.head, "in", round(time.time() - t0), "s", flush=True)
nov = Novelty(args.envs, device="cuda:1")
nov.load(torch.load(f"{args.run}/novelty.pt", weights_only=False))
got = []


def classes(b, learner):
    r = b["r_rev"][learner.burn + 2:learner.burn + 2 + learner.train]
    return r < -0.003, r > 0.0012, r.abs() < 1e-6


@torch.no_grad()
def measure(learner):
    s = {}
    learner.net.eval()
    for _ in range(args.batches):
        b = learner.fetch()
        got.clear()
        learner.losses(b)
        lp = got[0][:, learner.B:]
        for name, m in zip(("fall", "gain", "none"), classes(b, learner)):
            if m.any():
                s.setdefault(name, []).append(float(lp[m].mean()))
    learner.net.train()
    return {n: round(sum(v) / len(v), 3) for n, v in s.items()}


for unlike in (float(x) for x in args.unlike.split(",")):
    learner = Learner(copy.deepcopy(net).to("cuda:1"), replay, device="cuda:1", K=16, commit=8, seed=0, unlike=unlike)
    learner.load(ck["learner"])
    learner.bank = (nov.frozen, nov.protos[:nov.size].clone(), nov.tau)
    logps = learner.net.logps
    learner.net.logps = lambda *a, **k: (got.append(logps(*a, **k).sum(-1)) or logps(*a, **k))
    print(json.dumps({"unlike": unlike, "updates": 0} | measure(learner)), flush=True)
    t0 = time.time()
    for u in range(1, args.updates + 1):
        st = learner.update()
        if u % args.every == 0:
            health = {k: round(float(v), 4) for k, v in learner.diagnose(learner.fetch()).items() if k in ("dormant_actor", "gru_saturated")}
            print(json.dumps({"unlike": unlike, "updates": u, "ups": round(args.every / (time.time() - t0), 2), "ent": round(float(st["ent"]), 3), "w_mean": round(float(st["w_mean"]), 3), "lost": round(float(st["lost"]), 4)} | measure(learner) | health), flush=True)
            t0 = time.time()

replay.close()
