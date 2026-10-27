import collections
import copy

import cv2
import numpy as np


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
        out.seen = int(state["seen"])
        return out


def onehot(pads, factors):
    return np.concatenate([np.eye(k)[np.asarray(pads, np.int64)[..., j]] for j, k in enumerate(factors)], -1)


def actions(pads, seconds, factors):
    seconds = np.asarray(seconds, np.float64)
    if len(pads) != len(seconds) or not len(seconds) or not np.isfinite(seconds).all() or np.any(seconds <= 0):
        raise ValueError("invalid motion action duration")
    total = seconds.sum()
    n = max(1, round(total / .1))
    end = seconds.cumsum()
    begin = end - seconds
    edges = np.linspace(0, total, n + 1)
    overlap = np.maximum(0, np.minimum(edges[1:, None], end) - np.maximum(edges[:-1, None], begin)) / (total / n)
    timed = overlap @ onehot(pads, factors)
    return np.concatenate([timed.mean(0), (timed * np.linspace(-1, 1, n)[:, None]).mean(0)])


def context(flows, known, horizon, factors):
    return np.concatenate([[1.], np.asarray(flows).flatten(), onehot(known, factors).flatten(), [horizon]])


def grayscale(rgb):
    encoded = cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
    return cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)


def rate(a, b, seconds):
    if not 0 < seconds <= .15:
        raise ValueError("motion correspondence observation gap")
    field = cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 15, 3, 5, 1.2, 0)
    return (cv2.resize(field, (7, 5), interpolation=cv2.INTER_AREA) / np.asarray([a.shape[1], a.shape[0]]) / seconds).astype(np.float32).flatten()


class Stream:
    def __init__(self, factors, n, emit, segments):
        self.factors, self.emit, self.segments = list(factors), emit, segments
        self.previous, self.boundaries = [None] * n, [None] * n
        self.flows, self.pending = [[] for _ in range(n)], [[] for _ in range(n)]
        self.current = {}
        self.censored = 0

    def observe(self, t, images, previous, staged, first, intervals):
        for i, rgb in enumerate(images):
            image = grayscale(rgb)
            interval = None if intervals is None else intervals[i]
            try:
                if first[i] or self.previous[i] is None:
                    raise ValueError("new motion episode")
                pads, seconds = self.segments(interval, self.factors, self.boundaries[i])
                dt = float(seconds.sum())
                flow = rate(self.previous[i], image, dt)
            except ValueError:
                self.censored += len(self.pending[i])
                self.pending[i], self.flows[i] = [], []
                self.current.pop(i, None)
            else:
                for row in self.pending[i]:
                    if row["elapsed"] > 0:
                        row["pads"].extend(pads)
                        row["seconds"].extend(seconds)
                        row["motion"] += flow * dt
                        row["duration"] += dt
                    row["elapsed"] += dt
                    for h in (.3, 1.):
                        if h not in row["seen"] and row["elapsed"] + 1e-7 >= h and row["duration"] > 0:
                            out = {k: copy.deepcopy(row[k]) for k in ("body", "t", "flows", "known", "pads", "seconds")}
                            out |= {"target": row["motion"] / row["duration"], "elapsed": row["elapsed"], "horizon": h, "end_tick": t}
                            self.emit(out)
                            row["seen"].add(h)
                self.pending[i] = [r for r in self.pending[i] if len(r["seen"]) < 2]
                self.flows[i] = (self.flows[i] + [flow])[-2:]
                if len(self.flows[i]) == 2:
                    known = np.concatenate([previous[i], staged[i:i + 1]])
                    self.current[i] = (t, np.asarray(self.flows[i]).copy(), known.copy())
                    self.pending[i].append({"body": i, "t": t, "flows": np.asarray(self.flows[i]).copy(), "known": known.copy(),
                        "pads": [], "seconds": [], "motion": np.zeros(70), "duration": 0., "elapsed": 0., "seen": set()})
            self.previous[i] = image
            self.boundaries[i] = copy.deepcopy(interval) if interval and interval.get("complete") else None


class Online:
    def __init__(self, factors, n, archive, segments, replay_type, state=None, shuffle=False):
        self.factors, self.shuffle = list(factors), shuffle
        self.model = Linear(142 + 5 * sum(factors))
        self.data = [] if archive is None else replay_type(archive, None if state is None else state["data"])
        self.queue, self.batch = collections.deque(), []
        self.rng = np.random.default_rng(641330)
        self.goals, self.trace = {}, None
        if state is not None:
            self.model = Linear.restore(state["model"])
            self.batch = copy.deepcopy(state["batch"])
            self.rng.bit_generator.state = copy.deepcopy(state["rng"])
            self.goals = copy.deepcopy(state["goals"])
            self.trace = copy.deepcopy(state["trace"])
            if archive is None:
                self.data = copy.deepcopy(state["data"])
        self.published = self.model.weight.copy()
        self.stream = Stream(factors, n, self.add, segments)

    def observe(self, *event):
        if len(self.queue) >= 4096:
            raise RuntimeError("motion learner fell behind")
        self.queue.append(copy.deepcopy(event))

    def add(self, row):
        self.data.append(row)
        self.batch.append(row)
        if len(self.batch) < 32:
            return
        batch, self.batch = self.batch, []
        c = np.asarray([context(r["flows"], r["known"], r["elapsed"], self.factors) for r in batch])
        a = np.asarray([actions(r["pads"], r["seconds"], self.factors) for r in batch])
        order = np.arange(len(batch))
        if self.shuffle:
            for h in (.3, 1.):
                at = np.asarray([i for i, r in enumerate(batch) if r["horizon"] == h], np.int64)
                order[at] = self.rng.permutation(at)
        x = np.concatenate([c, a[order]], 1)
        y = np.asarray([r["target"] - r["flows"][-1] for r in batch])
        before = x[:1] @ self.model.weight
        self.model.add(x, y)
        self.published = self.model.weight.copy()
        self.trace = {"body": batch[0]["body"], "t": batch[0]["t"], "end_tick": batch[0]["end_tick"],
                      "rows": len(self.data), "seen": self.model.seen, "action_order": order.tolist(),
                      "before": before[0].tolist(), "after": (x[:1] @ self.model.weight)[0].tolist()}

    def update(self):
        before = self.model.seen
        while self.queue:
            self.stream.observe(*self.queue.popleft())
        return self.model.seen != before

    def choose(self, body, tick, candidates):
        current = self.stream.current.get(body)
        if body not in self.goals or current is None or current[0] != tick:
            return None
        _, flows, known = current
        c = context(flows, known, 1., self.factors)
        a = np.asarray([actions(p[:9], np.full(min(9, len(p)), .1), self.factors) for p in candidates])
        prediction = flows[-1] + c @ self.published[:len(c)] + a @ self.published[len(c):]
        return int(((prediction - self.goals[body]) ** 2).mean(1).argmin())

    def state(self):
        self.update()
        return {"model": self.model.state(), "data": self.data.state() if hasattr(self.data, "state") else copy.deepcopy(self.data),
                "batch": copy.deepcopy(self.batch), "rng": copy.deepcopy(self.rng.bit_generator.state), "goals": copy.deepcopy(self.goals),
                "trace": copy.deepcopy(self.trace), "boundary_censored": sum(map(len, self.stream.pending))}
