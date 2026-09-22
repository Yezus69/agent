import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from couch.agent.learn import Learner
from couch.agent.s1 import S1
from couch.agent.skills import Mind


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--goal", required=True)
    p.add_argument("--minutes", type=float, default=5)
    p.add_argument("--updates", type=int, default=3000)
    p.add_argument("--seed", type=int, default=29000)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    run, source = Path(args.run), Path(args.source)
    if run.exists() and not args.resume:
        raise SystemExit(f"{run} exists; learned checkpoints will not be overwritten")
    if args.resume and not (run / "ckpt.pt").exists():
        raise SystemExit("Resume requires an existing learned checkpoint")
    previous = json.loads((run / "meta.json").read_text()) if args.resume else {}
    meta = json.loads((source / "meta.json").read_text())
    initial = source / "initial.pt"
    if not initial.exists() and (source / "report.json").exists():
        initial = Path(json.loads((source / "report.json").read_text())["checkpoint"]).parent / "initial.pt"
    if not initial.exists() and not args.resume:
        raise SystemExit("Original untrained checkpoint is unavailable")
    mind = Mind(source / "mind")
    mind.refresh()
    version = mind.skills[args.goal].version
    pieces, digest = [], hashlib.sha256()
    for path in sorted((source / "replay").glob("*.npz")):
        if ".tmp" in path.name:
            continue
        digest.update(path.read_bytes())
        with np.load(path) as data:
            keep = (data["goal"] == args.goal) & (data["version"] == version)
            if "eligible" in data:
                keep &= data["eligible"]
            if keep.any():
                pieces.append({k: data[k][keep] for k in
                               ("h", "next_h", "act", "prior", "open", "reward", "terminal", "goal", "version", "elapsed")})
    if not pieces:
        raise SystemExit("No matching recorded transitions")
    data = {k: np.concatenate([part[k] for part in pieces]) for k in pieces[0]}
    if not np.any(data["terminal"] & (data["reward"] > 0)):
        raise SystemExit("No certified successes for the chosen effect")
    provenance = {"replay_source": str(source), "replay_sha256": digest.hexdigest(), "replay_goal": args.goal,
                  "replay_version": version, "replay_rows": len(data["act"]), "replay_shuffle": args.shuffle,
                  "replay_seed": args.seed, "representation_frozen": True}
    if args.resume and any(previous.get(k) != v for k, v in provenance.items()):
        raise SystemExit("Resume cannot change replay source, corpus, goal, version, seed or control")
    if args.shuffle:
        data["act"] = data["act"][np.random.default_rng(args.seed + 1).permutation(len(data["act"]))]
    checkpoint = torch.load((run if args.resume else source) / "ckpt.pt", map_location=args.device, weights_only=False)
    model = S1(meta["factors"], checkpoint["s1"]["pos"].shape[0], direct=checkpoint.get("direct", False)).to(args.device)
    model.load_state_dict(checkpoint["s1"])
    body = hashlib.sha256(str(model.direct).encode())
    for name, value in model.state_dict().items():
        if not name.startswith(("actor.", "value.", "success.")):
            body.update(name.encode())
            body.update(value.detach().cpu().contiguous().numpy().tobytes())
    if body.hexdigest() != meta.get("feature_sha256"):
        raise SystemExit("Replay and checkpoint frozen representations differ")
    learner = Learner(model, args.goal, version)
    if args.resume:
        learner.load_state_dict(checkpoint["replay"])
        if "replay_rng" in checkpoint:
            rng.bit_generator.state = checkpoint["replay_rng"]
        else:
            for _ in range(learner.updates):
                rng.integers(len(data["act"]), size=512)
    run.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        shutil.copytree(source / "mind", run / "mind")
        if (source / "episodes").exists():
            shutil.copytree(source / "episodes", run / "episodes", copy_function=os.link, ignore=shutil.ignore_patterns("*.tmp.npz"))
        shutil.copy2(source / "ckpt.pt", run / "baseline.pt")
    if not args.resume:
        shutil.copy2(initial, run / "initial.pt")
    meta |= provenance
    (run / "meta.json").write_text(json.dumps(meta))
    (run / "checkpoints").mkdir(exist_ok=True)
    base_updates = checkpoint["st"]["updates"] - learner.updates
    first_update = learner.updates

    def save():
        state = dict(checkpoint, s1=model.state_dict(), replay=learner.state_dict(),
                     replay_rng=rng.bit_generator.state,
                     st=checkpoint["st"] | {"updates": base_updates + learner.updates},
                     feature_sha256=meta["feature_sha256"])
        torch.save(state, run / "ckpt.tmp")
        os.replace(run / "ckpt.tmp", run / "ckpt.pt")
        archive = run / "checkpoints" / f"{learner.updates:06d}.pt"
        if not archive.exists():
            shutil.copy2(run / "ckpt.pt", archive)

    save()
    started = time.monotonic()
    while learner.updates < first_update + args.updates and time.monotonic() - started < args.minutes * 60 and not (run / "STOP").exists():
        indices = rng.integers(len(data["act"]), size=512)
        batch = {k: data[k][indices].tolist() if k == "goal" else torch.from_numpy(data[k][indices])
                 for k in ("h", "next_h", "act", "prior", "open", "reward", "terminal", "goal", "version", "elapsed")}
        row = learner.update(batch)
        if learner.updates % 100 == 0:
            row |= {"seconds": time.monotonic() - started}
            with (run / "log.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
        if learner.updates - first_update in (500, 1500):
            save()
    save()
