import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from couch.agent.learn import batch, prepare
from couch.agent.s1 import Motor



def diagnostic(source, device="cpu", checkpoint=None, initial=None, output=None, probes=False, evaluation_source=None):
    source, device = Path(source), torch.device(device)
    checkpoint = Path(checkpoint) if checkpoint else source / "ckpt.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("architecture") != "motor":
        raise ValueError("This diagnostic requires a visual action-effect checkpoint")
    factors = state["factors"]
    model = Motor(factors).to(device).eval()
    model.load_state_dict(state["s1"])
    initial = Path(initial) if initial else source / "initial.pt"
    first = torch.load(initial, map_location="cpu", weights_only=False)
    if first.get("architecture") != "motor" or first["factors"] != factors:
        raise ValueError("Initial model architecture or action factors differ")
    untrained = Motor(factors).to(device).eval()
    untrained.load_state_dict(first["s1"])
    if not torch.equal(state["s1"]["projection"], first["s1"]["projection"]):
        raise ValueError("Observation projections differ between checkpoints")
    keys = ("visual", "match", "query", "past_pad", "future_pad")
    modes, channels = ("observed", "shuffled_future", "initial", "zero_effect"), ("x", "y", "score", "area")
    totals = {mode: {} for mode in modes}
    episodes, training, heldout, files = {}, set(), set(), []
    digest, rng = hashlib.sha256(), np.random.default_rng(0)
    count = changed_first = changed_sequence = 0
    def accumulate(mode, name, error, mask):
        sums, counts = totals[mode].setdefault(name, (np.zeros((2, 4)), np.zeros((2, 4))))
        sums += np.where(mask, error, 0).sum(0)
        counts += mask.sum(0)

    paths = [source / "replay" / name for name in state["replay_files"]] if "replay_files" in state else sorted((source / "replay").glob("*.npz"))
    training_digest = None
    if evaluation_source:
        evaluation_source = Path(evaluation_source)
        meta = json.loads((evaluation_source / "meta.json").read_text())
        projection = hashlib.sha256(b"motor")
        projection.update(b"projection")
        projection.update(state["s1"]["projection"].contiguous().numpy().tobytes())
        if meta.get("factors") != factors or meta.get("feature_sha256") != projection.hexdigest():
            raise ValueError("Evaluation action factors or frozen projection differ")
        for path in paths:
            if ".tmp" in path.name:
                continue
            digest.update(path.read_bytes())
            with np.load(path, allow_pickle=False) as z:
                training.update(map(tuple, np.unique(np.stack([z[k] for k in ("session", "env", "ep")], 1), axis=0).tolist()))
        training_digest = digest.hexdigest()
        if state.get("replay_sha256") != training_digest:
            raise ValueError("Replay SHA256 differs from the data recorded by the trained checkpoint")
        digest = hashlib.sha256()
        paths = sorted((evaluation_source / "replay").glob("*.npz"))
    for path in paths:
        if ".tmp" in path.name:
            continue
        digest.update(path.read_bytes())
        with np.load(path, allow_pickle=False) as z:
            data = prepare({k: z[k] for k in z.files})
        if evaluation_source and training.intersection(map(tuple, np.unique(np.stack([data[k] for k in ("session", "env", "ep")], 1), axis=0).tolist())):
            raise ValueError(f"Evaluation episodes overlap training source in {path.name}")
        if not len(data["query"]):
            files.append({"name": path.name, "train": 0, "test": 0, "empty_targets": True})
            continue
        pad = data["pad"]
        if pad.shape != (len(data["visual"]), len(factors)) or not np.issubdtype(pad.dtype, np.integer) or not ((pad >= 0) & (pad < np.array(factors))).all():
            raise ValueError(f"Invalid executed pads in {path.name}")
        if not np.isfinite(data["visual"]).all() or not np.isfinite(data["query"]).all():
            raise ValueError(f"Nonfinite model inputs in {path.name}")
        if evaluation_source:
            indices = data["probe_centers"] if probes else data["centers"]
            heldout.update(tuple(int(data[k][i]) for k in ("session", "env", "ep")) for i in indices)
        else:
            training.update(tuple(map(int, row)) for row in data["train_episodes"])
            heldout.update(tuple(map(int, row)) for row in data["test_episodes"])
            indices = data["test_probes"] if probes else data["test"]
        files.append({"name": path.name, "train": len(data["train"]), "test": len(data["test"]),
                      "train_probes": len(data["train_probes"]), "test_probes": len(data["test_probes"]),
                      "presence_thresholds": dict(zip(data["names"].tolist(), data["hi"].tolist()))})
        identity = np.stack([data[k][indices] for k in ("session", "env", "ep")], 1)
        shuffled = indices.copy()
        for key in np.unique(identity, axis=0):
            group = np.flatnonzero((identity == key).all(1))
            order = rng.permutation(group)
            shuffled[order] = indices[np.roll(order, 1)]
        for lo in range(0, len(indices), 128):
            ix = indices[lo:lo + 128]
            values = batch(data, ix, device)
            actual = values["future_pad"]
            other = torch.as_tensor(data["pad"][shuffled[lo:lo + 128, None] + np.arange(1, 6)], device=device)
            changed_first += int((actual[:, 0] != other[:, 0]).any(-1).sum())
            changed_sequence += int((actual != other).flatten(1).any(-1).sum())
            values["future_pad"] = torch.stack([actual, other], 1)
            with torch.inference_mode(), torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                prediction = model(*(values[k] for k in keys))
                values["future_pad"] = actual[:, None]
                original = untrained(*(values[k] for k in keys))[:, 0]
            target = values["next_match"].float() - torch.nan_to_num(values["match"][:, -1].float())[:, :, None]
            mask = (values["mask"].bool() & torch.isfinite(target)).cpu().numpy()
            target = torch.nan_to_num(target)
            predictions = (prediction[:, 0], prediction[:, 1], original, torch.zeros_like(target))
            if not all(torch.isfinite(v).all() for v in predictions):
                raise ValueError(f"Nonfinite prediction in {path.name}")
            current_keys = [tuple(int(data[k][i]) for k in ("session", "env", "ep")) for i in ix]
            for mode, value in zip(modes, predictions):
                error = (value.float() - target).square().cpu().numpy()
                for j, name in enumerate(data["names"]):
                    accumulate(mode, str(name), error[:, j], mask[:, j])
                for i, key in enumerate(current_keys):
                    row = episodes.setdefault(key, {name: {"sse": 0.0, "count": 0} for name in modes})[mode]
                    row["sse"] += float(np.where(mask[i], error[i], 0).sum())
                    row["count"] += int(mask[i].sum())
            count += len(ix)
    if training & heldout or not training or not heldout or not count:
        raise ValueError("Whole-episode split overlaps or lacks training/held-out examples")
    if state.get("replay_sha256") != (training_digest or digest.hexdigest()):
        raise ValueError("Replay SHA256 differs from the data recorded by the trained checkpoint")
    metrics = {}
    for mode, targets in totals.items():
        metrics[mode] = {}
        for name, (sums, counts) in targets.items():
            metrics[mode][name] = {str(h): {channel: {"mse": float(sums[i, j] / counts[i, j]) if counts[i, j] else None, "n": int(counts[i, j])} for j, channel in enumerate(channels)} for i, h in enumerate((1, 5))}
        sums = sum(v[0] for v in targets.values())
        counts = sum(v[1] for v in targets.values())
        metrics[mode]["all_targets"] = {str(h): {"mse": float(sums[i].sum() / counts[i].sum()) if counts[i].sum() else None, "n": int(counts[i].sum())} for i, h in enumerate((1, 5))}
    report = {"status": "audited", "claim": "Held-out prediction only; no gameplay or causal control claim.",
              "inference_precision": "bf16_autocast" if device.type == "cuda" else "fp32",
              "checkpoint_updates": state.get("learner", {}).get("updates", state.get("st", {}).get("updates", 0)),
              "horizons": state.get("learner", {}).get("horizons", [1, 5]), "training_geometry_mask": state.get("learner", {}).get("geometry_mask", "unrecorded"),
              "probes_only": probes, "geometry_mask": "endpoint_score_ge_hi", "mask_description": "Endpoint score >= presence threshold; excludes fixed targets. Scores remain evaluated without a presence mask.",
              "checkpoint": str(checkpoint), "initial": str(initial), "replay_sha256": training_digest or digest.hexdigest(),
              "transitions": count, "train_episodes": sorted(training), "test_episodes": sorted(heldout),
              "shuffle": {"method": "Deranged future-pad windows within each held-out episode; observations and past pads unchanged.",
                          "changed_first_pad_fraction": changed_first / count, "changed_sequence_fraction": changed_sequence / count},
              "metrics": metrics, "episodes": [{"key": key, **{m: {"mse": r["sse"] / r["count"] if r["count"] else None, "n": r["count"]} for m, r in rows.items()}} for key, rows in sorted(episodes.items())],
              "files": files}
    if evaluation_source:
        report |= {"evaluation_source": str(evaluation_source), "evaluation_replay_sha256": digest.hexdigest(),
                   "evaluation_selection": "All valid probe centres" if probes else "All valid centres",
                   "training_source_episodes": len(training), "evaluation_episodes": len(heldout)}
    destination = Path(output) if output else source / "motor_diagnostic.json"
    temporary = destination.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(report, indent=2))
    temporary.replace(destination)
    print(json.dumps({"report": str(destination), "transitions": count, "episodes": len(heldout),
                      "shuffle": report["shuffle"], "mse": {m: row["all_targets"] for m, row in metrics.items()}}))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint")
    parser.add_argument("--initial")
    parser.add_argument("--output")
    parser.add_argument("--probes", action="store_true")
    parser.add_argument("--evaluation-source")
    args = parser.parse_args()
    torch.set_num_threads(4)
    diagnostic(**vars(args))
