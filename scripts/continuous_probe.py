import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from couch.agent import body, continuous
from couch.agent.motor import Dyn
from couch.agent.policy import grow
from scripts.motor_sense import view


def dataset(run, limit=512):
    meta = json.loads((run / "store/meta.json").read_text())
    n, factors = meta["n"], meta["factors"]
    if meta["stride"] != 1:
        raise ValueError("consequences require every observed frame")
    source = run / "body/decisions.bin"
    decisions = np.memmap(source, body.dec_dtype(len(factors)), "r")
    read = lambda name, dtype, shape: view(run / "store", name, dtype, shape, n)
    tokens, feet = read("tok", np.int8, (15, 20, 64)), read("foot", np.float16, (5,))
    pads, ticks, flags = read("pad", np.int8, (len(factors),)), read("tick", np.int64, ()), read("flag", np.uint8, ())
    count = min(map(len, (tokens, feet, pads, ticks, flags)))
    eligible, excluded = [], {}
    for j in np.flatnonzero(decisions["xp"]):
        d = decisions[j]
        t, b = int(d["t"]), int(d["body"])
        reason = None
        if t < 2 or t + 10 >= count:
            reason = "boundary"
        elif not np.array_equal(ticks[t - 2:t + 11, b], np.arange(t - 2, t + 11)):
            reason = "ticks"
        elif np.any(flags[t - 2:t + 11, b] & 7):
            reason = "episode"
        elif not np.array_equal(pads[t + 1:t + 10, b], d["futs"][d["pick"], :9]):
            reason = "interrupted"
        elif not np.isfinite(feet[t - 2:t + 1, b]).all():
            reason = "missing_input"
        if reason:
            excluded[reason] = excluded.get(reason, 0) + 1
        else:
            eligible.append(int(j))
    rng, chosen = np.random.default_rng(641050), []
    for b in range(n):
        pool = [j for j in eligible if decisions[j]["body"] == b]
        chosen.extend(rng.choice(pool, min(limit, len(pool)), replace=False).tolist())
    chosen.sort(key=lambda j: (int(decisions[j]["t"]), int(decisions[j]["body"])))
    rows, candidates, picks = [], [], []
    for j in chosen:
        d = decisions[j]
        t, b = int(d["t"]), int(d["body"])
        for horizon in (3, 10):
            rows.append({"tok3": np.asarray(tokens[t - 2:t + 1, b]).copy(), "prev": np.asarray(pads[t - 2:t, b]).astype(np.int64),
                         "foot3": np.asarray(feet[t - 2:t + 1, b]).astype(np.float32), "pads": np.asarray(pads[t:t + horizon, b]).astype(np.int64),
                         "seconds": np.full(horizon, .1, np.float32), "target": np.asarray(tokens[t + horizon, b]).copy(),
                         "t": t, "body": b, "source": j, "horizon": horizon / 10})
            staged = np.broadcast_to(pads[t, b], (body.K, 1, len(factors)))
            candidates.append(np.concatenate([staged, d["futs"][:, :horizon - 1]], axis=1).astype(np.int64))
            picks.append(int(d["pick"]))
    return rows, candidates, np.asarray(picks), factors, {"excluded": excluded, "eligible_clips": len(eligible), "selected_clips": len(chosen),
            "by_body": {str(b): sum(r["body"] == b for r in rows) // 2 for b in range(n)}, "source": str(source)}


@torch.no_grad()
def evaluate(net, rows, candidates, picks, device):
    errors, wrong_errors, ranks, chosen, unchanged = [], [], [], [], []
    for i in range(0, len(rows), 16):
        rr = rows[i:i + 16]
        x = continuous.batch(rr, device)
        args = (x["tok3"], x["prev"], x["foot3"])
        target = x["target"].float() / 64
        pred = net.predict(*args, x["pads"], x["seconds"])
        wrong = x["pads"].clone()
        for length in sorted({len(r["pads"]) for r in rr}):
            at = torch.tensor([j for j, r in enumerate(rr) if len(r["pads"]) == length], device=device)
            wrong[at, 1:] = x["pads"][at.roll(1), 1:]
        wp = net.predict(*args, wrong, x["seconds"])
        errors.extend((pred - target).square().mean((1, 2, 3)).cpu().tolist())
        wrong_errors.extend((wp - target).square().mean((1, 2, 3)).cpu().tolist())
        unchanged.extend((x["tok3"][:, -1].float() / 64 - target).square().mean((1, 2, 3)).cpu().tolist())
        for j, r in enumerate(rr):
            cp = torch.as_tensor(candidates[i + j], device=device)[None]
            seconds = torch.full(cp.shape[:3], .1, device=device)
            score = net.candidates(*(v[j:j + 1] for v in args), cp, seconds, target[j:j + 1])[0]
            pick = int(picks[i + j])
            different = (cp[0] != cp[0, pick]).any((-1, -2))
            others = score[different]
            ranks.append(float(((score[pick] > others).float() + .5 * (score[pick] == others).float()).mean()) if len(others) else .5)
            chosen.append(int(score.argmax()))
    return {"mse": float(np.mean(errors)), "wrong_action_mse": float(np.mean(wrong_errors)), "unchanged_mse": float(np.mean(unchanged)),
            "pairwise_rank": float(np.mean(ranks)), "errors": errors, "ranks": ranks, "choices": chosen,
            "by_body": {str(b): {"rows": sum(r["body"] == b for r in rows),
                "mse": float(np.mean([e for e, r in zip(errors, rows) if r["body"] == b])),
                "rank": float(np.mean([e for e, r in zip(ranks, rows) if r["body"] == b]))} for b in sorted({r["body"] for r in rows})}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=641050)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--limit", type=int, default=512)
    p.add_argument("--replay", type=int, default=8)
    p.add_argument("--dynamics", choices=("hold", "ticks"), default="hold")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True, exist_ok=True)
    parent = a.run / "body/final.pt"
    sha = lambda path: hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
    original = sha(parent)
    saved = torch.load(parent, map_location="cpu", weights_only=False)
    rows, candidates, picks, factors, supply = dataset(a.run, a.limit)
    base = torch.load(saved["meta"]["manifest"]["parent_path"], map_location="cpu", weights_only=False)
    dyn = Dyn(factors).eval()
    dyn.load_state_dict(grow(dyn.state_dict(), base["dyn"]))
    learner = continuous.Learner(dyn, a.device, a.seed, replay=a.replay, shuffle=a.shuffle, dynamics=a.dynamics)
    held = [i for i, r in enumerate(rows) if r["body"] % 4 == 3]
    train = [i for i, r in enumerate(rows) if r["body"] % 4 != 3]
    if len(held) < 40 or len(train) < 128:
        raise ValueError("insufficient independent own-play clips")
    hr, hc, hp = [rows[i] for i in held], [candidates[i] for i in held], picks[held]
    curve = [{"seen": 0, "updates": 0, "held": evaluate(learner.net, hr, hc, hp, a.device)}]
    print(json.dumps({"supply": supply, "train": len(train), "held": len(held), "frozen": curve[0]["held"]["mse"]}), flush=True)
    marks = sorted({len(train) // 4, len(train) // 2, len(train)})
    begin, trace = 0, None
    for mark in marks:
        for i in train[begin:mark]:
            learner.add(rows[i])
        while learner.update():
            if learner.steps == 2:
                trace = copy.deepcopy(learner.last_trace)
        result = evaluate(learner.net, hr, hc, hp, a.device)
        point = {"seen": len(learner.data), "updates": learner.steps, "held": result}
        curve.append(point)
        checkpoint = learner.state()
        torch.save({"diagnostic_only": True, "parent": str(parent), "parent_sha256": original, "continuous": checkpoint}, a.out / f"ckpt_{mark}.pt")
        first_copy = continuous.Learner(dyn, a.device, a.seed, shuffle=a.shuffle, state=checkpoint)
        second_copy = continuous.Learner(dyn, a.device, a.seed, shuffle=a.shuffle, state=checkpoint)
        for _ in range((learner.batch + learner.replay - 1) // learner.replay):
            first_copy.add(learner.data[-1])
            second_copy.add(learner.data[-1])
        first, second = first_copy.update(), second_copy.update()
        if not first or not second or first_copy.last_trace != second_copy.last_trace or any(not torch.equal(x, second_copy.net.state_dict()[k]) for k, x in first_copy.net.state_dict().items()):
            raise AssertionError("continuation changed the next update")
        del first_copy, second_copy, checkpoint
        print(json.dumps({"seen": mark, "updates": learner.steps, **{k: result[k] for k in ("mse", "wrong_action_mse", "pairwise_rank")}, "resume_exact": True}), flush=True)
        begin = mark
    report = {"seed": a.seed, "shuffle": a.shuffle, "parent_sha256": original, "supply": supply, "curve": curve, "trace": trace,
              "trace_row": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in learner.data[trace["indexes"][0]].items() if k not in ("tok3", "target", "foot3")},
              "limits": ["Own-play predictive/action-retrieval instrument; no frozen gameplay claim.", "Two held bodies, clustered clips; future goal is available only to the scorer, never the predictor.",
                         "Fixed-duration source; native mixed-duration consumer tested separately."]}
    assert sha(parent) == original
    (a.out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
