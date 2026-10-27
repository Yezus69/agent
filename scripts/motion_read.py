import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.motion_probe import Linear, evaluate, inputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    rows, before, actions, recent, target, picks, equivalent, supply = inputs(a.run, a.out / "adjacent_flow.npz", 128)
    if any(n < 64 for n in supply["by_body"].values()):
        raise ValueError("fresh source has fewer than64 independent clips per body")
    ids = np.arange(len(rows))
    report = {"supply": supply, "checkpoints": {}, "frozen": evaluate(Linear(before.shape[1] + actions.shape[-1]), before, actions, recent, target, picks, equivalent, ids, rows)}
    paths = sorted(a.models.glob("*.npz"))
    if len(paths) != 12:
        raise ValueError("expected all12 immutable earlier/later checkpoints")
    for path in paths:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as z:
            model = Linear.restore(z)
        result = evaluate(model, before, actions, recent, target, picks, equivalent, ids, rows)
        result["by_body"] = {str(b): evaluate(model, before, actions, recent, target, picks, equivalent,
            np.asarray([i for i, r in enumerate(rows) if r["body"] == b]), rows)["by_horizon"] for b in sorted({r["body"] for r in rows})}
        result |= {"sha256": sha, "seen": int(model.seen)}
        if sha != hashlib.sha256(path.read_bytes()).hexdigest():
            raise AssertionError("frozen read changed weights")
        report["checkpoints"][path.stem] = result
        print(json.dumps({"checkpoint": path.stem, "by_horizon": result["by_horizon"]}), flush=True)
    (a.out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
