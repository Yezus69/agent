import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from couch.agent import body, credit
from couch.agent.motor import Dyn
from couch.agent.policy import grow


def samples(source, labels):
    z = np.load(source / "sensor.npz", allow_pickle=False)
    factors = json.loads((source / "sensor.json").read_text())["factors"]
    data, ids, excluded = [], [], []
    for label in map(json.loads, labels.read_text().splitlines()):
        if label.get("duplicate") or not label["measurement"]["valid"]:
            continue
        i = label["row"]
        if (label["body"], label["t"]) != (z["body"][i], z["t"][i]):
            raise ValueError("visual and action records differ")
        error = np.asarray(label["measurement"]["error"]) * [3.2, 2.4]
        for j, horizon in enumerate((3, 10), 1):
            if np.any(z["flags"][i, :horizon + 1] & 7):
                excluded.append([i, horizon, "visual boundary"])
                continue
            row = np.zeros((), credit.dtype(len(factors)))
            for key in ("t", "body", "h0", "pick", "prop"):
                row[key] = z[key][i]
            length = horizon - 1
            row["target"], row["length"] = i, length
            row["valid"], row["randomized"] = True, True
            row["before"], row["after"] = error[0], error[j]
            row["pads"][:length] = z["actual"][i, 1:horizon]
            row["matched"] = np.array_equal(row["pads"][:length], z["planned"][i, z["pick"][i], :length])
            if not row["matched"]:
                raise ValueError("randomized candidate was interrupted in source")
            data.append(row)
            ids.append(i)
    return np.array(data, credit.dtype(len(factors))), np.array(ids), z, factors, excluded


@torch.no_grad()
def evaluate(net, dyn, data, planned, ids):
    net.eval()
    prediction, permuted, choices = np.zeros((len(data), 2)), np.zeros((len(data), 2)), np.zeros(len(data), int)
    rng = np.random.default_rng(1729)
    for length in np.unique(data["length"]):
        index = np.flatnonzero(data["length"] == length)
        rows = data[index]
        h0 = torch.tensor(rows["h0"].copy()).float()
        before = torch.tensor(rows["before"].copy()).float()
        pads = torch.tensor(rows["pads"].copy()).long()[:, None]
        prediction[index] = net(credit.features(dyn, h0, pads, length), before, length)[:, 0].numpy()
        shuffled = pads[rng.permutation(len(rows))]
        permuted[index] = net(credit.features(dyn, h0, shuffled, length), before, length)[:, 0].numpy()
        futures = torch.tensor(planned[ids[index]].copy()).long()
        choices[index] = net.scores(credit.features(dyn, h0, futures, length), before, length).argmax(1).numpy()
    errors = np.linalg.norm(prediction - data["after"], axis=1) * 100
    shuffle_errors = np.linalg.norm(permuted - data["after"], axis=1) * 100
    return {"mean_error_px": float(errors.mean()), "median_error_px": float(np.median(errors)),
            "action_permuted_error_px": float(shuffle_errors.mean()), "error_px": errors.tolist(),
            "prediction": prediction.tolist(), "hypothetical_choices": choices.tolist(),
            "by_length": {str(int(k)): float(errors[data["length"] == k].mean()) for k in np.unique(data["length"])}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replay", type=int, default=64)
    p.add_argument("--seeds", default="641040,641041,641042")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sha = lambda path: hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
    parent_sha = sha(a.parent)
    saved = torch.load(a.parent, map_location="cpu", weights_only=False)
    parent_path = Path(saved["meta"]["manifest"]["parent_path"])
    base = torch.load(parent_path, map_location="cpu", weights_only=False)
    data, ids, z, factors, excluded = samples(a.source, a.labels)
    np.save(a.out / "rows.npy", data)
    dyn = Dyn(factors).eval()
    dyn.load_state_dict(grow(dyn.state_dict(), base["dyn"]))
    heads = body.Heads().eval()
    heads.load_state_dict(saved["ctrl"])
    train, held = np.flatnonzero(data["body"] % 4 != 3), np.flatnonzero(data["body"] % 4 == 3)
    if len(train) < 32 or len(held) < 12:
        raise ValueError("insufficient validated rows for declared diagnostic")
    report = {"parent": str(a.parent), "parent_sha256": parent_sha, "dyn_parent": str(parent_path), "labels_sha256": sha(a.labels),
              "rows": len(data), "train_rows": len(train), "held_rows": len(held), "held_clips": len(np.unique(ids[held])),
              "excluded": excluded, "arms": [], "unit": "pixels of relative visible body/reference error; not gameplay success"}
    for seed in map(int, a.seeds.split(",")):
        for shuffled in (False, True):
            torch.manual_seed(seed)
            learner = credit.Learner(heads.C, dyn, len(factors), "cpu", "cpu", True, seed=seed, batch=16, replay=a.replay)
            learner.sensor_validated = True
            rows = data[train].copy()
            if shuffled:
                rng = np.random.default_rng(seed)
                for length in np.unique(rows["length"]):
                    at = np.flatnonzero(rows["length"] == length)
                    rows["pads"][at] = rows["pads"][rng.permutation(at)].copy()
            frozen = evaluate(learner.live, dyn, data[held], z["planned"], ids[held])
            learner.inbox.extend(rows)
            curve = [{"updates": 0, "seen": 0, "held": frozen}]
            marks = {1, max(1, len(rows) * a.replay // 64), max(1, len(rows) * a.replay // 32)}
            while learner.update():
                if learner.steps in marks:
                    curve.append({"updates": learner.steps, "seen": learner.seen, "held": evaluate(learner.live, dyn, data[held], z["planned"], ids[held])})
            learner.net = copy.deepcopy(learner.live).eval()
            final = evaluate(learner.net, dyn, data[held], z["planned"], ids[held])
            curve.append({"updates": learner.steps, "seen": learner.seen, "held": final})
            arm = "shuffled" if shuffled else "learn"
            training = evaluate(learner.net, dyn, data[train], z["planned"], ids[train])
            item = {"seed": seed, "arm": arm, "updates": learner.steps, "replay_used": learner.used, "curve": curve, "training": training,
                    "changed_hypothetical_choices": sum(x != y for x, y in zip(frozen["hypothetical_choices"], final["hypothetical_choices"]))}
            report["arms"].append(item)
            state = learner.state()
            state["sensor_validated"] = False
            torch.save({"diagnostic_only": True, "parent_sha256": parent_sha, "motor": state, "torch_rng": torch.get_rng_state()}, a.out / f"{arm}_{seed}.pt")
            print(json.dumps({"arm": arm, "seed": seed, "updates": learner.steps, "held_error_px": final["mean_error_px"],
                              "permuted_error_px": final["action_permuted_error_px"], "frozen_error_px": frozen["mean_error_px"],
                              "changed_hypothetical_choices": item["changed_hypothetical_choices"]}), flush=True)
    report["trace"] = {"source_row": int(ids[train[0]]), "source_decision": int(z["row"][ids[train[0]]]),
                       "stored_row": {k: data[train[0]][k].tolist() for k in data.dtype.names},
                       "staged_pad": z["actual"][ids[train[0]], 0].tolist(), "future_is_input": False,
                       "duration": "staged pad 0.1s, then each selected acknowledged pad 0.1s; horizon includes the staged interval"}
    assert sha(a.parent) == parent_sha
    (a.out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
