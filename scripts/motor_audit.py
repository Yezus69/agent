import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from couch.agent import body
from couch.agent.land import auc
from couch.agent.motor import Dyn
from couch.agent.policy import grow


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def execution(rows):
    chosen = rows["futs"][np.arange(len(rows)), rows["pick"]]
    equal = (chosen == rows["exe"]).all(-1)
    return {"n": len(rows), **{f"first{k}_exact": int(equal[:, :k].all(1).sum()) for k in (3, 9, 10)},
            "all20_exact": int(equal.all(1).sum()), "same_pad_by_tick": equal.sum(0).tolist()}


def decomposition(q, state, pick, y):
    q, state, y = np.asarray(q, float), np.asarray(state, float), np.asarray(y, float)
    advantage = q - q.mean(1, keepdims=True)
    logits = state[:, None] + advantage
    chosen = logits[np.arange(len(y)), pick]
    rank = (q > q[np.arange(len(y)), pick, None]).sum(1)
    return {"n": len(y), "state_bce": float((np.logaddexp(0, state) - y * state).mean()),
            "full_bce": float((np.logaddexp(0, chosen) - y * chosen).mean()),
            "candidate_permuted_bce": float((np.logaddexp(0, logits) - y[:, None] * logits).mean()),
            "rank_auc": auc(-rank, y == 1), "rank": rank.tolist()}


def routes(heads, x, c, goals):
    params = list(heads.named_parameters())
    outputs = {"consequence": heads.consequences(torch.stack([x[:, 0], x[:, 0]], 1)).sum(),
               "reach": heads.r(x, goals, torch.ones(len(x))).sum(),
               "state_value": heads.v(x[:, 0, :256], c).sum(), "command_action": heads.q(x, c).sum()}
    out = {}
    for name, value in outputs.items():
        grads = torch.autograd.grad(value, [p for _, p in params], allow_unused=True)
        names = [key for (key, _), grad in zip(params, grads) if grad is not None]
        out[name] = {"modules": sorted({key.split('.')[0] for key in names}),
                     "choice_parameter_tensors_reached": sum(key.startswith(("fA.", "gA.")) for key in names)}
    return out


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit(run):
    folder = run / "body"
    path, dtype = folder / "decisions.bin", body.dec_dtype(9)
    if path.stat().st_size == 0 or path.stat().st_size % dtype.itemsize:
        raise ValueError("empty or partial decision evidence")
    data = np.memmap(path, dtype=dtype, mode="r")
    steps = {r["id"]: r for r in jsonl(folder / "steps.jsonl")}
    checks = [r for r in jsonl(folder / "learn.jsonl") if r.get("kind") == "check"]
    masks = {"all": np.ones(len(data), bool), "randomized": data["xp"], "labelled": data["y"] >= 0,
             "held_randomized_binary": data["held"] & data["xp"] & np.isin(data["y"], [0., 1.]) & (data["c"] >= 0)}
    ev = data[masks["held_randomized_binary"]].copy()
    if not len(ev) or len(np.unique(ev["y"])) != 2:
        raise ValueError("both held-out outcome classes required")
    labelled = data[masks["labelled"]]
    age = np.array([steps[int(r["step"])]["label"]["at"] - int(r["t"]) for r in labelled])
    _, repeats = np.unique(labelled["step"], return_counts=True)
    out = {"source": str(run), "evidence_sha256": {name: digest(folder / name) for name in ("decisions.bin", "steps.jsonl", "learn.jsonl", "final.pt")},
           "execution": {key: execution(data[mask]) for key, mask in masks.items()},
           "labels": {"decisions": len(labelled), "step_verdicts": len(repeats), "median_decisions_per_verdict": float(np.median(repeats)),
                      "median_decision_to_outcome_seconds": float(np.median(age) / 10), "more_than_2_2_seconds": int((age > 22).sum()),
                      "more_than_5_seconds": int((age > 50).sum())},
           "held_bodies": {str(int(i)): {"n": int((ev["body"] == i).sum()), "positive": int(((ev["body"] == i) & (ev["y"] == 1)).sum()),
                                          "steps": int(len(np.unique(ev["step"][ev["body"] == i])))} for i in np.unique(ev["body"])},
           "recorded_final_check": checks[-1] if checks else None}
    sd = torch.load(folder / "final.pt", map_location="cpu", weights_only=False)
    factors = sd["resume"]["config"]["factors"]
    saved = sd["resume"]["data"]
    if body.dec_dtype(len(factors)) != dtype or len(saved) != len(data):
        raise ValueError("checkpoint and decision log schema or length differ")
    for field in ("t", "body", "pick", "exe", "y"):
        if not np.array_equal(saved[field], data[field]):
            raise ValueError(f"checkpoint and decision log differ in {field}")
    parent = Path(sd["meta"]["manifest"]["parent_path"])
    out["parent"] = {"path": str(parent), "sha256": digest(parent)}
    if out["parent"]["sha256"] != sd["meta"]["manifest"]["parent"]:
        raise ValueError("parent hash mismatch")
    dyn = Dyn(factors).eval()
    dyn.load_state_dict(grow(dyn.state_dict(), torch.load(parent, map_location="cpu", weights_only=False)["dyn"]), strict=False)
    table = sd["resume"]["words"]["table"]
    nets = {}
    for key, field in (("learned", "heads"), ("shuffled_labels", "base")):
        nets[key] = body.Heads().eval()
        nets[key].load_state_dict(sd[field])
    values = {name: {key: [] for key in ("q", "v", "tail_q")} for name in nets}
    for start in range(0, len(ev), 32):
        rows = ev[start:start + 32]
        h0, pads = torch.tensor(rows["h0"].copy(), dtype=torch.float32), torch.tensor(rows["futs"].copy(), dtype=torch.long)
        c = table[rows["c"].astype(np.int64)].float()
        tail = pads.clone()
        tail[:, :, 10:] = pads[:, torch.arange(body.K).roll(1), 10:]
        with torch.no_grad():
            x, xt = body.feat(dyn, h0, pads), body.feat(dyn, h0, tail)
            for name, net in nets.items():
                values[name]["q"].append(net.q(x, c).numpy())
                values[name]["v"].append(net.v(h0, c).numpy())
                values[name]["tail_q"].append(net.q(xt, c).numpy())
        if start == 0:
            out["gradient_routes"] = routes(nets["learned"], x[:2], c[:2], torch.tensor(rows["goals"][:2, 1].copy(), dtype=torch.float32))
    out["heads"] = {}
    for name, value in values.items():
        q, v, tailq = (np.concatenate(value[key]) for key in ("q", "v", "tail_q"))
        scores = decomposition(q, v, ev["pick"], ev["y"])
        scores["by_body"] = {}
        for i in np.unique(ev["body"]):
            m = ev["body"] == i
            scores["by_body"][str(int(i))] = decomposition(q[m], v[m], ev["pick"][m], ev["y"][m])
        scores["unexecuted_tail_intervention"] = {"n": len(ev), "top_candidate_changed": int((q.argmax(1) != tailq.argmax(1)).sum()),
                                                 "mean_absolute_score_change": float(np.abs(q - tailq).mean()),
                                                 "max_absolute_score_change": float(np.abs(q - tailq).max())}
        out["heads"][name] = scores
    row = ev[np.flatnonzero(ev["y"] == 1)[0]]
    s = steps[int(row["step"])]
    out["example"] = {"body": int(row["body"]), "decision_tick": int(row["t"]), "step": int(row["step"]), "instruction": s["do"],
                      "outcome_tick": s["label"]["at"], "label": float(row["y"]), "grade": s.get("grade"),
                      "selected_candidate": int(row["pick"]), "planned_pads": row["futs"][row["pick"]].tolist(), "submitted_pads": row["exe"].tolist()}
    out["limits"] = ["Two held-out bodies are not a powered causal learning experiment.",
                     "Replay exe records submitted pads; this source used paced lock-step training.",
                     "A selected one-second prefix can identify a treatment under subsequent policy; the unexecuted suffix is not that treatment.",
                     "Delayed grades and action associations do not establish which tick caused an outcome.",
                     "Tail intervention changes only model inputs; it does not execute a counterfactual in the game.",
                     "Final live heads reproduce the check source, not the lagged published controller.",
                     "No network update, gameplay, thinker call, telemetry label or control-policy change occurs."]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = audit(args.run.resolve())
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps({key: out[key] for key in ("labels", "gradient_routes", "heads")}, indent=2))


if __name__ == "__main__":
    main()
