import argparse
import json
import time
from pathlib import Path

import torch

from couch.agent.archive import Archive, stores
from couch.agent.learn import Learner, tensors
from couch.agent.policy import Policy
from couch.agent.wm import Feed, Model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=int, default=1)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=50)
    ap.add_argument("--hist", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--widm", type=float, default=1.0)
    ap.add_argument("--save-min", type=float, default=20.0)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--winv", type=float, default=0.0)
    ap.add_argument("--wslow", type=float, default=0.0)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--wplace", type=float, default=0.0)
    ap.add_argument("--init", default="", help="start from this checkpoint's weights (fresh optimiser) when the run has no ckpt.pt yet")
    ap.add_argument("--extra", default="", help="comma-separated extra store dirs added to Archive.stores()")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    S = stores() + [Path(x) for x in a.extra.split(",") if x]
    data, val = Feed(Archive(S, seed=a.seed), a.hist), Feed(Archive(S, seed=a.seed + 99), a.hist)
    ck = out / "ckpt.pt"
    if ck.exists():
        lr = Learner.build(torch.load(ck, map_location="cpu", weights_only=False), data, a.device, batch=a.batch, seq=a.seq, lr=a.lr, every=a.every, chunk=bool(a.chunk))
    elif a.init:
        st = torch.load(a.init, map_location="cpu", weights_only=False)
        m, p = Model(**(st["cfg"] | {"winv": a.winv, "wslow": a.wslow, "wplace": a.wplace})), Policy(**st["pcfg"])
        m.load_state_dict(st["model"], strict=False)
        p.load_state_dict(st["policy"])
        lr = Learner(m, data, a.device, batch=a.batch, seq=a.seq, lr=a.lr, every=a.every, policy=p, chunk=bool(a.chunk))
        lr.prior = st["prior"].to(lr.dev)
    else:
        lr = Learner(Model(block=a.block, widm=a.widm, winv=a.winv, wslow=a.wslow, wplace=a.wplace), data, a.device, batch=a.batch, seq=a.seq, lr=a.lr, every=a.every, chunk=bool(a.chunk))
    info = {"args": vars(a), "stores": [str(x) for x in S], "held_bodies": [b.tolist() for b in data.ar.bodies["held"]], "params": sum(p.numel() for p in lr.model.parameters()), "policy_params": sum(p.numel() for p in lr.policy.parameters()), "resumed_step": lr.n}
    print(json.dumps(info), flush=True)
    json.dump(info, open(out / "info.json", "w"), indent=1)
    log = open(out / "log.jsonl", "a")
    t0 = last = time.time()
    n0 = lr.n
    while time.time() - t0 < a.hours * 3600:
        m = lr.step()
        if lr.n % 100 == 0:
            m |= {"step": lr.n, "sec": round(time.time() - t0, 1), "ups": round((lr.n - n0) / (time.time() - t0), 3), "vram_gb": round(torch.cuda.max_memory_allocated(lr.dev) / 2 ** 30, 2)}
            if lr.n % 1000 == 0:
                lr.model.eval()
                with torch.no_grad(), lr.amp():
                    bt = tensors(val.sample(a.batch, a.seq, split="held"), lr.dev)
                    v = lr.model.loss(bt["tokens"], bt["pad"].long())
                m |= {f"val_{k}": float(x) for k, x in v.items()}
            log.write(json.dumps(m) + "\n")
            log.flush()
        if time.time() - last > a.save_min * 60:
            lr.calibrate(val)
            lr.save(ck)
            torch.save(lr.state_dict(), out / f"ckpt_{lr.n:07d}.pt")
            last = time.time()
    lr.save(ck)


if __name__ == "__main__":
    if not {"-h", "--help"} & set(__import__("sys").argv) and f"/runs/lab/{__import__('os').environ.get('LAB_CARD', '-')}/" not in str(__import__("pathlib").Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
