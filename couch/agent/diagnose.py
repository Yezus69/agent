import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from couch.agent.s1 import BOUND
def diagnostic(source, device="cpu", checkpoint=None):
    source, device = Path(source), torch.device(device)
    meta = json.loads((source / "meta.json").read_text())
    ckpt = torch.load(checkpoint or source / "ckpt.pt", map_location="cpu", weights_only=False)
    state, direct, factors = ckpt["s1"], ckpt.get("direct", False), meta["factors"]
    digest = hashlib.sha256(str(direct).encode())
    for name, value in state.items():
        if not name.startswith(("actor.", "value.", "success.")):
            digest.update(name.encode())
            digest.update(value.detach().contiguous().numpy().tobytes())
    errors, differences, goals, films = [], [], {}, {}
    count = checked = missing = mismatched = not_recorded = 0
    offsets, examples = {i: 0 for i in (-3, -2, -1, 1, 2, 3)}, []
    if digest.hexdigest() != meta.get("feature_sha256"):
        errors.append("Frozen feature SHA256 differs from collector metadata")
    head = {k: v.to(device) for k, v in state.items() if k.startswith("actor.") or k == "base"}
    fields = "h next_h act prior open mu goal version segment env ep tick elapsed reward terminal".split()
    def check(ok, message):
        if not ok:
            raise ValueError(message)
    for path in sorted((source / "replay").glob("*.npz")):
        if ".tmp" in path.name:
            continue
        try:
            with np.load(path, allow_pickle=False) as z:
                data = {k: z[k] for k in fields}
                eligible = z["eligible"] if "eligible" in z else np.ones(len(data["act"]), bool)
            n, width = len(data["act"]), sum(factors)
            check(eligible.shape == (n,) and np.isin(eligible, (0, 1)).all(), "Invalid training eligibility")
            shapes = {"h": (n, head["actor.0.weight"].shape[1]), "next_h": (n, head["actor.0.weight"].shape[1]),
                      "act": (n, len(factors)), **{k: (n, width) for k in ("prior", "open", "mu")}}
            check(all(v.shape == shapes.get(k, (n,)) for k, v in data.items()), "Replay shapes differ")
            check(all(np.isfinite(v).all() for k, v in data.items() if k != "goal"), "Nonfinite replay value")
            for k in ("act", "version", "segment", "env", "ep", "tick"):
                check(np.issubdtype(data[k].dtype, np.integer) and (data[k] >= 0).all(), f"Invalid {k}")
            check((data["act"] < np.array(factors)).all(), "Pad outside action factors")
            check(np.isin(data["open"], (0, 1)).all() and np.isin(data["terminal"], (0, 1)).all(), "Invalid mask")
            check(((data["elapsed"] >= 0.5) & (data["elapsed"] <= 1.5)).all(), "Invalid elapsed ticks")
            check(np.isin(data["reward"], (0, 1)).all() and (data["reward"] <= data["terminal"]).all(), "Invalid reward")
            check(data["goal"].dtype.kind in "US" and (data["goal"] != "").all() and ((data["mu"] >= 0) & (data["mu"] <= 1)).all(), "Invalid goal/probability")
            check(all(np.allclose(p.sum(1), 1, atol=1e-3) for p in np.split(data["mu"], np.cumsum(factors)[:-1], 1)), "Unnormalized factors")
            with torch.no_grad():
                h = torch.as_tensor(data["h"], device=device).float()
                r = F.linear(F.relu(F.linear(h, head["actor.0.weight"], head["actor.0.bias"])), head["actor.2.weight"], head["actor.2.bias"])
                r = r if direct else BOUND * torch.tanh(r / BOUND)
                logits = torch.as_tensor(data["prior"], device=device).float() + head["base"] + r * torch.as_tensor(data["open"], device=device)
                probs = torch.cat([p.softmax(-1) for p in logits.split(factors, -1)], -1).cpu().numpy()
            check(np.isfinite(probs).all(), "Nonfinite reconstructed probabilities")
            differences.append(np.abs(probs - data["mu"]).ravel())
            count += n
            for i, goal in enumerate(data["goal"]):
                row = goals.setdefault(str(goal), {"transitions": 0, "eligible": 0, "terminal_success": 0, "terminal_failure": 0})
                row["transitions"] += 1
                row["eligible"] += int(eligible[i])
                row["terminal_success" if data["reward"][i] else "terminal_failure"] += int(data["terminal"][i])
                key = (int(data["env"][i]), int(data["ep"][i]))
                if meta.get("recorded_envs") is not None and key[0] >= meta["recorded_envs"]:
                    not_recorded += 1
                    continue
                if key not in films:
                    films[key] = {}
                    for clip in sorted((source / "episodes").glob(f"e{key[0]:02d}_{key[1]:05d}_*.npz")):
                        if ".tmp" not in clip.name:
                            with np.load(clip, allow_pickle=False) as z:
                                check(len(z["off"]) == len(z["pad"]) + 1, f"Missing film frames: {clip.name}")
                                films[key].update({int(z["tick0"]) + j: pad for j, pad in enumerate(z["pad"])})
                tick, pad = int(data["tick"][i]) + 1, data["act"][i]
                actual = films[key].get(tick)
                missing += int(actual is None)
                checked += int(actual is not None)
                bad = actual is not None and not np.array_equal(actual, pad)
                mismatched += int(bad)
                if bad or actual is None:
                    candidates = [off for off in offsets if np.array_equal(films[key].get(tick + off), pad)]
                    for off in candidates:
                        offsets[off] += 1
                    if len(examples) < 8:
                        examples.append({"env": key[0], "ep": key[1], "expected_film_tick": tick, "missing": actual is None, "matching_offsets": candidates})
        except (ValueError, KeyError, OSError, TypeError) as error:
            errors.append(f"{path.name}: {error}")
    diff = np.concatenate(differences) if differences else np.array([])
    if count == 0 or not np.isfinite(diff).all() or diff.max() > 1e-3 or mismatched:
        errors.append("Empty replay, actor probability error above 1e-3, or film pad mismatch")
    report = {"status": "failed" if errors else "incomplete" if missing else "passed", "transitions": count,
              "feature_sha256": digest.hexdigest(), "probability_error": {"max": float(diff.max()) if len(diff) else None, "p99": float(np.percentile(diff, 99)) if len(diff) else None, "tolerance": 1e-3},
              "film": {"checked": checked, "not_recorded": not_recorded, "missing": missing, "mismatched": mismatched, "candidate_offsets": offsets, "examples": examples}, "goals": goals, "errors": errors}
    print(json.dumps(report, indent=2))
    return report
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    raise SystemExit({"passed": 0, "failed": 1, "incomplete": 2}[diagnostic(args.source, args.device, args.checkpoint)["status"]])
