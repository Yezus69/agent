import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.adapter.sm64 import BUTTONS, SPEC
from couch.configs import load
from couch.learn.losses import idm_loss
from couch.memory.replay import Replay
from couch.student.heads import IDM
from couch.student.rssm import neutral


@torch.no_grad()
def evaluate(net, x, a, ids, batch):
    hits = torch.zeros(len(net.sizes), device=x.device)
    nz_hits, counts, ce = hits.clone(), hits.clone(), hits.clone()
    center = torch.tensor(neutral(SPEC.factors), device=x.device)
    for ix in ids.split(batch):
        logits = net.net(x[ix]).split(net.sizes, -1)
        hit = torch.stack([lg.argmax(-1) == a[ix, j] for j, lg in enumerate(logits)], -1)
        nz = a[ix] != center
        hits += hit.sum(0)
        nz_hits += (hit & nz).sum(0)
        counts += nz.sum(0)
        ce += torch.stack([F.cross_entropy(lg, a[ix, j], reduction="sum") for j, lg in enumerate(logits)])
    return dict(
        n=len(ids),
        nonneutral_counts=counts.int().cpu().tolist(),
        nonneutral_acc=[h / n if n else None for h, n in zip(nz_hits.tolist(), counts.tolist(), strict=True)],
        all_acc=(hits / len(ids)).tolist(),
        ce=(ce / len(ids)).tolist(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("replay", type=Path)
    parser.add_argument("--out", dest="output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--updates", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shift", type=int, default=0)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    args = parser.parse_args()
    if args.updates < 0:
        parser.error("--updates must be nonnegative")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    cfg, replay = load("sm64"), Replay.open(args.replay)
    ic, opt_cfg = cfg["perception"]["idm"], cfg["learn"]["opt"]
    w, h = cfg["adapter"]["framebuffer"]
    net = IDM(SPEC.factors, h // 16, w // 16, ic["hidden"]).to(device)
    n, m, batch = len(replay), replay.m, ic["stream_B"]
    if n < 2:
        parser.error("replay has no transitions")
    if m["F"].shape[1] != net.rows * net.cols or m["a"].shape[1] != len(net.sizes):
        parser.error("replay must match the configured SM64 framebuffer and action factors")
    ids = np.arange(max(1, 1 - args.shift), min(n, n - args.shift))
    valid = ~m["pre_pca"][:n].astype(bool) & ~m["ambiguous"][:n].astype(bool)
    valid[1:] &= m["pre_pca"][: n - 1] == 0
    ids = ids[valid[ids] & valid[ids + args.shift]]
    splits = {
        name: torch.tensor(np.flatnonzero((ids % 5 == 0) == held), device=device)
        for name, held in (("train", False), ("holdout", True))
    }
    if any(not len(ix) for ix in splits.values()):
        parser.error("replay needs valid post-PCA pairs in both modulo-5 splits")
    x = torch.empty(len(ids), 2304, device=device)
    with torch.no_grad():
        for start in range(0, len(ids), batch):
            ix = ids[start : start + batch]
            f0 = torch.tensor(m["F"][ix - 1], device=device).float()
            delta = torch.tensor(m["F"][ix], device=device).float() - f0
            grid = F.adaptive_avg_pool2d(delta.reshape(-1, net.rows, net.cols, 128).permute(0, 3, 1, 2), (4, 4))
            x[start : start + len(ix)] = torch.cat([f0.mean(1), delta.mean(1), grid.permute(0, 2, 3, 1).flatten(1)], -1)
    a = torch.tensor(m["a_exposure"][ids + args.shift].astype(np.int64), device=device)
    params = [
        {"params": [p for p in net.parameters() if (p.ndim > 1) == decay], "weight_decay": opt_cfg["wd"] * decay}
        for decay in (True, False)
    ]
    opt = torch.optim.AdamW(params, lr=opt_cfg["lr_wm"], betas=tuple(opt_cfg["betas"]), eps=opt_cfg["eps"], fused=False)
    equal = np.all(m["a_exposure"][1:n] == m["a"][: n - 1], axis=1)
    report = dict(
        replay=str(args.replay.resolve()),
        seed=args.seed,
        device=str(device),
        torch_version=torch.__version__,
        config_sha256=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
        precision=args.precision,
        evaluation_precision="fp32",
        matmul_precision="highest",
        label_offset_ticks=args.shift,
        replay_ticks=n,
        pair_ticks=[int(ids[0]), int(ids[-1])],
        split="holdout: pair endpoint t % 5 == 0; training: all other endpoints",
        factors=["stick_l", *BUTTONS],
        input=ic["input"],
        batch=batch,
        updates=args.updates,
        optimizer={k: opt_cfg[k] for k in ("lr_wm", "wd", "betas", "eps", "warmup", "clip_wm")},
        optimizer_fused=False,
        loss_weight=cfg["learn"]["loss_w"]["idm"],
        exposure_equality=dict(n=len(equal), equal=int(equal.sum())),
        rows=[],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    for step in range(args.updates + 1):
        if step % 500 == 0 or step == args.updates:
            stats = {name: evaluate(net, x, a, ix, batch) for name, ix in splits.items()}
            row = dict(step=step, elapsed_s=time.monotonic() - started, **stats)
            report["rows"].append(row)
            tmp = args.output.with_suffix(args.output.suffix + ".tmp")
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
            tmp.replace(args.output)
            progress = {k: v["nonneutral_acc"][0] for k, v in stats.items()}
            print(json.dumps(dict(step=step, elapsed_s=row["elapsed_s"], stick_acc=progress)), flush=True)
        if step == args.updates:
            break
        ix = splits["train"][torch.randint(len(splits["train"]), (batch,), device=device)]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, torch.bfloat16, enabled=args.precision == "bf16"):
            loss = report["loss_weight"] * idm_loss(
                net.net(x[ix]).split(net.sizes, -1), a[ix], torch.ones(batch, device=device)
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), opt_cfg["clip_wm"])
        for group in opt.param_groups:
            group["lr"] = opt_cfg["lr_wm"] * min(1, (step + 1) / opt_cfg["warmup"])
        opt.step()


if __name__ == "__main__":
    main()
