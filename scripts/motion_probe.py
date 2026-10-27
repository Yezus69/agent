import argparse
import functools
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.cause_probe import features
from scripts.continuous_probe import dataset
from scripts.motor_sense import view


class Linear:
    def __init__(self, size, output=70):
        self.gram = np.eye(size, dtype=np.float64)
        self.cross = np.zeros((size, output), np.float64)
        self.weight = np.zeros_like(self.cross)
        self.seen = 0

    def add(self, x, y):
        self.gram += x.T @ x
        self.cross += x.T @ y
        self.seen += len(x)
        self.weight = np.linalg.solve(self.gram, self.cross)

    def state(self):
        return {"gram": self.gram.copy(), "cross": self.cross.copy(), "weight": self.weight.copy(), "seen": self.seen}

    @classmethod
    def restore(cls, state):
        out = cls(len(state["gram"]))
        out.gram, out.cross, out.weight = (state[k].copy() for k in ("gram", "cross", "weight"))
        out.seen = state["seen"]
        return out


def extract(run, rows, cache):
    n = json.loads((run / "store/meta.json").read_text())["n"]
    index = view(run / "store", "thumb", np.int64, (2,), n)
    identity = np.asarray([[r["body"], r["t"], r["source"]] for r in rows[::2]])
    with (run / "store/thumb.dat").open("rb") as stream:
        @functools.lru_cache(maxsize=512)
        def frame(body, tick):
            offset, length = map(int, index[tick, body])
            if offset < 0 or length <= 0:
                raise ValueError("missing own image")
            stream.seek(offset)
            image = cv2.imdecode(np.frombuffer(stream.read(length), np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError("invalid own image")
            return image

        @functools.lru_cache(maxsize=512)
        def flow(body, tick):
            a, b = frame(body, tick), frame(body, tick + 1)
            field = cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 15, 3, 5, 1.2, 0)
            return (cv2.resize(field, (7, 5), interpolation=cv2.INTER_AREA) / np.asarray([a.shape[1], a.shape[0]]) / .1).astype(np.float32).flatten()

        measured = np.asarray([[flow(int(b), int(t) + lag) for lag in range(-2, 10)] for b, t, _ in identity])
    np.savez(cache, identity=identity, lags=np.arange(-2, 10), flow=measured)


def inputs(run, cache, limit=256):
    rows, candidates, picks, factors, supply = dataset(run, limit)
    _, actions, _, _, equivalent = features(rows, candidates, picks, factors, "cpu")
    actions, equivalent = actions.numpy().astype(np.float64), equivalent.numpy()
    if not cache.exists():
        extract(run, rows, cache)
    with np.load(cache) as z:
        identity = np.asarray([[r["body"], r["t"], r["source"]] for r in rows[::2]])
        if not np.array_equal(z["identity"], identity) or not np.array_equal(z["lags"], np.arange(-2, 10)):
            raise ValueError("adjacent flow source identity changed")
        flow = z["flow"].astype(np.float64)
    before, recent, target = [], [], []
    for i, r in enumerate(rows):
        f = flow[i // 2]
        known = np.concatenate([r["prev"], r["pads"][:1]])
        pads = np.concatenate([np.eye(k)[known[:, j]] for j, k in enumerate(factors)], 1).flatten()
        before.append(np.concatenate([[1], f[:2].flatten(), pads, [r["horizon"]]]))
        recent.append(f[1])
        target.append(f[3:round(r["horizon"] * 10) + 2].mean(0))
    return rows, np.stack(before), actions, np.stack(recent), np.stack(target), picks, equivalent, supply


def evaluate(model, before, actions, recent, target, picks, equivalent, ids, rows):
    d = before.shape[1]
    common = recent[ids] + before[ids] @ model.weight[:d]
    predictions = common[:, None] + actions[ids] @ model.weight[d:]
    errors = ((predictions - target[ids, None]) ** 2).mean(-1)
    actual = errors[np.arange(len(ids)), picks[ids]]
    different = ~equivalent[ids, picks[ids]]
    ranks = (((actual[:, None] < errors) + .5 * (actual[:, None] == errors)) * different).sum(1) / different.sum(1).clip(1)
    wrong = (errors * different).sum(1) / different.sum(1).clip(1)
    result = {"rows": len(ids), "mse": float(actual.mean()), "wrong_action_mse": float(wrong.mean()), "rank": float(ranks.mean()),
              "ranks": ranks.tolist(), "errors": actual.tolist()}
    result["by_horizon"] = {str(h): {"rows": int(sum(rows[int(i)]["horizon"] == h for i in ids)),
        "rank": float(ranks[[rows[int(i)]["horizon"] == h for i in ids]].mean()),
        "mse": float(actual[[rows[int(i)]["horizon"] == h for i in ids]].mean())} for h in (.3, 1.0)}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    rows, before, actions, recent, target, picks, equivalent, supply = inputs(a.run, a.cache)
    train = np.asarray([i for i, r in enumerate(rows) if r["body"] % 4 != 3])
    held = np.asarray([i for i, r in enumerate(rows) if r["body"] % 4 == 3])
    actual = actions[np.arange(len(rows)), picks]
    models = {name: Linear(before.shape[1] + actions.shape[-1]) for name in ("learn", "frozen", "shuffle_641300", "shuffle_641301", "shuffle_641302")}
    supplied, supplied_indexes = {"learn": actual}, {"learn": np.arange(len(rows))}
    marks = (0, 256, 1024, len(train))
    for seed in (641300, 641301, 641302):
        rng, wrong, source = np.random.default_rng(seed), actual.copy(), np.arange(len(rows))
        for begin, end in zip(marks[:-1], marks[1:]):
            for h in (.3, 1.):
                at = np.asarray([i for i in train[begin:end] if rows[int(i)]["horizon"] == h])
                source[at] = rng.permutation(at)
                wrong[at] = actual[source[at]]
        supplied[f"shuffle_{seed}"] = wrong
        supplied_indexes[f"shuffle_{seed}"] = source
    curves, trace, begin = {k: [] for k in models}, {}, 0
    for mark in marks:
        at = train[begin:mark]
        for name, model in models.items():
            if mark and name != "frozen":
                x = np.concatenate([before[at], supplied[name][at]], 1)
                y = target[at] - recent[at]
                for start in range(0, len(at), 32):
                    model.add(x[start:start + 32], y[start:start + 32])
                    if begin == start == 0:
                        d = before.shape[1]
                        pred = recent[at[:32], None] + (before[at[:32]] @ model.weight[:d])[:, None] + actions[at[:32]] @ model.weight[d:]
                        scores = -((pred - target[at[:32], None]) ** 2).mean(-1)
                        changed = np.flatnonzero(scores.argmax(1) != 0)
                        j = int(changed[0]) if len(changed) else 0
                        i = int(at[j])
                        trace[name] = {"row": {k: rows[i][k] for k in ("body", "t", "source", "horizon")},
                                       "update_indexes": at[:32].tolist(), "supplied_action_source": int(supplied_indexes[name][i]),
                                       "supplied_action_descriptor": supplied[name][i].tolist(), "executed_pads": rows[i]["pads"].tolist(), "target": target[i].tolist(),
                                       "prediction_before": recent[i].tolist(), "prediction_after": (recent[i] + x[j] @ model.weight).tolist(),
                                       "scores_after": scores[j].tolist(), "choice_before": 0, "choice_after": int(scores[j].argmax()),
                                       "action_weight_norm": float(np.linalg.norm(model.weight[d:]))}
                path = a.out / f"{name}_{mark}.npz"
                np.savez(path, **model.state(), indexes=at, action_sources=supplied_indexes[name][at], source=str(a.run))
                with np.load(path) as z:
                    restored = Linear.restore(z)
                twin = Linear.restore(model.state())
                restored.add(x[:1], y[:1])
                twin.add(x[:1], y[:1])
                if not np.array_equal(restored.weight, twin.weight):
                    raise AssertionError("motion learner resume changed next update")
            result = evaluate(model, before, actions, recent, target, picks, equivalent, held, rows)
            fitted = evaluate(model, before, actions, recent, target, picks, equivalent, train[:mark] if mark else train, rows)
            curves[name].append({"exposure": mark, "seen": model.seen, "held": result, "train": fitted})
            print(json.dumps({"arm": name, "exposure": mark, "seen": model.seen, "mse": result["mse"], "rank": result["rank"], "train_rank": fitted["rank"], "by_horizon": result["by_horizon"]}), flush=True)
        begin = mark
    (a.out / "report.json").write_text(json.dumps({"supply": supply, "curves": curves, "trace": trace,
        "limits": ["Diagnostic regularized linear forward head; no gameplay/control or original lifetime modification.",
                   "One deterministic learning fit and three shuffled-action draws, not three independent learning seeds.",
                   "Development split only; target is mean adjacent image motion, not endpoint displacement."]}, indent=2))


if __name__ == "__main__":
    main()
