import argparse
import time
from pathlib import Path

import numpy as np
import torch

from couch.agent.archive import Run, stores
from couch.agent.motor import Flow, decode, onehot
from couch.agent.wm import CAMDIR, FACT, avatar, cammotion, flowfield, parallax

HEADS = "/home/yezus/agent/runs/motor/labels/flow/flow_head.pt"


@torch.no_grad()
def store(flow, run, dev, rows=96, kind="cam"):
    w = 3 if kind == "cam" else 2
    out = Path(CAMDIR) / (str(run.root).split("/runs/")[1].replace("/", "_") + (".bin" if kind == "cam" else ".par.bin"))
    n, tok, pad, foot = run.n, run.v["tok"], run.v["pad"], run.v["foot"]
    R = min(len(tok), len(pad), len(foot))
    done = out.stat().st_size // (n * 2 * w) if out.exists() else 0
    if done >= R:
        return out, 0
    fh = open(out, "r+b" if out.exists() else "wb")
    fh.seek(done * n * 2 * w)
    if done == 0:
        fh.write(np.full((1, n, w), np.nan if kind == "par" else 0, np.float16).tobytes())
        done = 1
    for r0 in range(done, R, rows):
        r1 = min(r0 + rows, R)
        t = torch.from_numpy(np.array(tok[r0 - 1:r1])).to(dev)
        p = torch.from_numpy(np.asarray(pad[max(r0 - 2, 0):r1]).astype(np.int64)).to(dev)
        if r0 < 2:
            p = torch.cat([p[:1], p])
        f = torch.from_numpy(np.asarray(foot[r0:r1]).astype(np.float32)).to(dev)
        a, b = t[:-1].flatten(0, 1), t[1:].flatten(0, 1)
        prev = torch.cat([onehot(p[:-2].flatten(0, 1), FACT), onehot(p[1:-1].flatten(0, 1), FACT)], -1)
        with torch.autocast("cuda", torch.bfloat16):
            o = flowfield(flow, decode(a).permute(0, 3, 1, 2), decode(b).permute(0, 3, 1, 2), prev).float()
        av = avatar(f.flatten(0, 1))
        c = cammotion(o, av)
        if kind == "par":
            c = parallax(o, av, c)
        fh.write(c.view(r1 - r0, n, w).cpu().numpy().astype(np.float16).tobytes())
    fh.close()
    return out, R - done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("stores", nargs="?", default="")
    ap.add_argument("--kind", default="cam", choices=("cam", "par"))
    a = ap.parse_args()
    dev = torch.device(a.device)
    Path(CAMDIR).mkdir(parents=True, exist_ok=True)
    flow = Flow(FACT).to(dev).eval()
    flow.load_state_dict(torch.load(HEADS, map_location=dev))
    for run in sorted((Run(s, settle=0) for s in (stores() if not a.stores else [Path(x) for x in a.stores.split(",")])), key=lambda r: r.R):
        t0 = time.time()
        out, k = store(flow, run, dev, kind=a.kind)
        print(out, k, "rows", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
