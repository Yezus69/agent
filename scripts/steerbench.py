import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent import body
from couch.agent.motor import Dyn, Flow, Foot, Head, Proposer
from couch.agent.policy import grow

FACT = [25] + [2] * 8


class Words:
    def vectors(self, ids):
        return F.normalize(torch.randn(len(ids), 256, generator=torch.Generator().manual_seed(0)), dim=1)


def main():
    p = argparse.ArgumentParser(description="H5 for D026: time observe + act of the steering body with every body steering to a target and no experiments (every decision closed loop, the worst case), the pointer training beside it on the same GPU, per re-plan period; the encoder, tokens, HUD reader and the heads' training come on top (learn4's frame-to-pad p99 about 22 ms)")
    p.add_argument("--parent", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--ticks", type=int, default=600)
    p.add_argument("--periods", default="1,2,3,5")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev, n = torch.device(a.device), a.envs
    sd = torch.load(a.parent, map_location="cpu", weights_only=False)
    dyn, foot, flow, reflex = Dyn(FACT).to(dev).eval(), Foot().to(dev).eval(), Flow(FACT).to(dev).eval(), Head().to(dev).eval()
    dyn.load_state_dict(grow(dyn.state_dict(), sd["dyn"]), strict=False)
    foot.load_state_dict(sd["foot"])
    flow.load_state_dict(sd["flow"])
    reflex.load_state_dict(sd["reflex"])
    tok = torch.randint(-60, 60, (1, 15, 20, 64), dtype=torch.int8, generator=torch.Generator().manual_seed(0)).expand(n, -1, -1, -1).contiguous().to(dev)
    frames, hud, first = torch.zeros(n, 240, 320, 3, dtype=torch.uint8, device=dev), torch.tensor([[1, 4, 0, 0]] * n), np.zeros(n, bool)
    out = {"envs": n, "ticks": a.ticks, "device": str(dev), "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", "periods": {}}
    for period in [int(x) for x in a.periods.split(",")]:
        b = body.Body(dyn, foot, flow, Proposer(reflex, n), n, FACT, dev, words=Words(), learn=True, force=True, xp=(0.0, 0.0), replan=period)
        g = torch.Generator().manual_seed(period)
        for k in range(1500):
            b.pt.add(torch.randint(-60, 60, (15, 20, 64), dtype=torch.int8, generator=g), [{"x": float(16 * (k % 20) + 8), "y": float(16 * (k % 15) + 8), "c": j, "did": k, "body": k % 3, "t": 0} for j in range(2)])
        for i in range(n):
            b.queue[i] = [dict(do="go to the thing", done_when="", within=10 ** 6, c=-1, tc=0, target="thing", tk=0, ask=0, plan=0, k=0, hint=None)]
        b.start()
        dt = []
        for _ in range(a.ticks):
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            b.see(frames)
            b.observe(tok, None, hud, None, first)
            b.act(None, None, None, None).sample()
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt.append((time.perf_counter() - t0) * 1000)
        b.halt = True
        b.thread.join(30)
        d = np.array(dt[50:])
        out["periods"][period] = {"ms_p50": round(float(np.median(d)), 2), "ms_p99": round(float(np.percentile(d, 99)), 2), "ms_max": round(float(d.max()), 2), "steer_ticks": int(b.counts["steer_ticks"]),
                                  "steer_exec": int(b.counts["steer_exec"]), "replans": int(b.counts["replans"]), "decisions": int(b.counts["decisions"]), "experiments": int(b.counts["experiments"]),
                                  "pointer_updates": int(b.pt.steps)}
        print(json.dumps({period: out["periods"][period]}), flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
