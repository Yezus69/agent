import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.archive import Archive, stores
from couch.agent.learn import Learner
from couch.agent.wm import Feed


@torch.no_grad()
def unit(lr, feed, n=512, lag=20):
    md = lr.model.eval()
    keys = feed.keys(n, md.ctx + lag + 1, "held", np.zeros(n, bool))
    out = []
    for i in range(0, n, 32):
        x = feed.read(keys[i:i + 32], md.ctx + lag + 1)
        with lr.amp():
            z = md.place(md.encode(x["tokens"].to(lr.dev)).float())
        out.append((z[:, md.ctx - 1] - z[:, md.ctx - 1 + lag]).pow(2).sum(-1).cpu())
    return float(torch.cat(out).median())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/yezus/agent/runs/s5/learner/jepa/v2/gate_final.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="on", choices=("on", "shuffled"))
    ap.add_argument("--minutes", type=float, default=25.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    feed = Feed(Archive(stores(), seed=a.seed), st["cfg"]["ctx"])
    lr = Learner.build({k: v for k, v in st.items() if k not in ("opt", "popt")}, feed, a.device, mode=a.mode, heads=True, seed=a.seed)
    for h in (lr.model.ep, lr.model.es):
        for m in h.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
    lr.opt = torch.optim.AdamW([q for q in lr.model.parameters() if q.requires_grad], lr=3e-4, weight_decay=1e-3)
    lr.lr, lr.warm = 3e-4, 200
    lr.unit = unit(lr, feed)
    info = {"parent": a.ckpt, "parent_step": st["step"], "mode": a.mode, "seed": a.seed, "unit": lr.unit, "unit_rule": "median over 512 held-out windows of the summed squared non-viewpoint latent distance between a frame and the frame 20 ticks later (the planner's reach cost scale)",
            "stores": [str(s) for s in stores()], "labels": "runs/s5/loopon/labels (couch/agent/ledger.py PARAMS)", "trained": "value head + event heads ep/es (re-initialised); encoder, predictor and policy frozen"}
    json.dump(info, open(out / "info.json", "w"), indent=1)
    t0, last, n0 = time.time(), time.time(), lr.n
    log = open(out / "log.jsonl", "a")
    while time.time() - t0 < a.minutes * 60:
        m = lr.step()
        if lr.n % 100 == 0:
            log.write(json.dumps({"step": lr.n, "t": round(time.time() - t0, 1)} | {k: v for k, v in m.items() if isinstance(v, (int, float))}) + "\n")
            log.flush()
        if time.time() - last > 300:
            last = time.time()
            lr.save(out / "ckpt.pt")
    lr.step_rate = (lr.n - n0) / (time.time() - t0)
    lr.save(out / "ckpt.pt")
    json.dump(info | {"updates": lr.n - n0, "updates_per_s": round(lr.step_rate, 2)}, open(out / "info.json", "w"), indent=1)
    print("done", lr.n - n0, flush=True)
    os._exit(0)


if __name__ == "__main__":
    if not {"-h", "--help"} & set(__import__("sys").argv) and f"/runs/lab/{__import__('os').environ.get('LAB_CARD', '-')}/" not in str(__import__("pathlib").Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
