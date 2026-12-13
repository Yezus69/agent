"""Extract only information available before a randomized intervention."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from couch.brain.action_effects import ActionEffects
from couch.brain.cawl_schema import read_transitions, validate
from couch.brain.intervention_value import control_features, observation_features
from scripts.train_effects import contexts


def decision_history(folder, history, basis):
    data = read_transitions(folder)
    validate(data)
    with np.load(folder / "vision.npz") as record:
        if str(record["basis"]) != basis:
            raise ValueError("different visual basis")
        t, b = data["tick"], data["body"]
        ids, past = contexts(record["index"], data, t, b, history)
        view = record["cls"][ids]
    grid = np.load(folder / "patches.npy", mmap_mode="r")
    return grid[ids], view, past, data


@torch.inference_mode()
def extract(net, path, basis, device):
    frames, views, past, data = decision_history(path, net.history, basis)
    result = {k: torch.as_tensor(data[k], device=device)
              for k in ("hold", "candidates", "action", "mu", "body", "tick")}
    history = torch.from_numpy(past).to(device)
    result["vision"] = observation_features(net, torch.from_numpy(frames).to(device),
                                            torch.from_numpy(views).to(device), history)
    result["controls"], result["edits"] = control_features(net, history, result["candidates"], result["hold"])
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise ValueError("nonfinite input features")
    return {k: v.cpu().contiguous() for k, v in result.items()}


def run(args):
    torch.cuda.set_device(args.device)
    weights = torch.load(args.encoder, weights_only=True, map_location="cpu")
    net = ActionEffects(**weights["shape"])
    net.load_state_dict(weights["weights"])
    net.to(args.device).eval()
    signature = hashlib.sha256(args.encoder.read_bytes()).hexdigest()
    for folder in args.data:
        cfg = json.loads((folder / "config.json").read_text())
        if tuple(cfg["buttons"]) != weights["buttons"]:
            raise ValueError("different controls")
        dst = folder / "features.pt"
        if dst.exists():
            raise FileExistsError(dst)
        record = extract(net, folder, weights["basis"], args.device)
        torch.save(dict(**record, encoder=signature, player=cfg["sha256"]), dst)
        print(folder, len(record["tick"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--data", type=Path, nargs="+", required=True)
    run(p.parse_args())
