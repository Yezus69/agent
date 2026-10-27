import collections
import copy
import threading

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
        self.lock = threading.RLock()
        self.rows = collections.deque()
        self.control, self.report, self.learning = None, None, False
        if state is not None:
            self.model = Linear.restore(state["model"])
            self.batch = copy.deepcopy(state["batch"])
            self.rng.bit_generator.state = copy.deepcopy(state["rng"])
            self.goals = copy.deepcopy(state["goals"])
            self.trace = copy.deepcopy(state["trace"])
            self.control = copy.deepcopy(state.get("control"))
            if archive is None:
                self.data = copy.deepcopy(state["data"])
        self.published = self.model.weight.copy()
        self.version = (self.published, self.model.seen)
        self.stream = Stream(factors, n, self.add, segments)

    def enable(self, bank=None, seed=0, learn=False, report=None):
        if self.control is None or not learn:
            if bank is None:
                if self.control is None:
                    raise ValueError("motion control needs remembered own-motion goals")
                bank = self.control["bank"]
            bank = np.asarray(bank, np.float32)
            if bank.ndim != 2 or bank.shape[1] != 70 or not len(bank) or not np.isfinite(bank).all():
                raise ValueError("invalid remembered motion goals")
            self.control = {"bank": bank.copy(), "seed": int(seed), "rng": {}, "active": {}}
        elif bank is not None and not np.array_equal(bank, self.control["bank"]):
            raise ValueError("continuing motion goal repertoire changed")
        self.learning, self.report = learn, report
        self.stream.emit = self.emit

    def emit(self, row):
        if self.learning:
            self.rows.append(row)
        if self.report is not None and row["horizon"] == 1.:
            self.report("motion_outcomes.jsonl", {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in row.items()
                if k in ("body", "t", "end_tick", "target", "elapsed", "horizon")})

    def sense(self, *event):
        with self.lock:
            self.stream.observe(*event)

    def target(self, body, tick):
        active = self.control["active"].get(body)
        if active is None or tick // 30 != active["start"] // 30:
            rng = np.random.default_rng(self.control["seed"] + 104729 * body)
            if body in self.control["rng"]:
                rng.bit_generator.state = self.control["rng"][body]
            index = int(rng.integers(len(self.control["bank"])))
            self.control["rng"][body] = copy.deepcopy(rng.bit_generator.state)
            active = {"start": tick - tick % 30, "index": index}
            self.control["active"][body] = active
        self.goals[body] = self.control["bank"][active["index"]].copy()
        return active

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
        self.version = (self.published, self.model.seen)
        self.trace = {"body": batch[0]["body"], "t": batch[0]["t"], "end_tick": batch[0]["end_tick"],
                      "rows": len(self.data), "seen": self.model.seen, "action_order": order.tolist(),
                      "before": before[0].tolist(), "after": (x[:1] @ self.model.weight)[0].tolist()}

    def update(self):
        before = self.model.seen
        while self.queue:
            self.stream.observe(*self.queue.popleft())
        while self.rows:
            self.add(self.rows.popleft())
        return self.model.seen != before

    def choose(self, body, tick, candidates):
        current = self.stream.current.get(body)
        if body not in self.goals or current is None or current[0] != tick:
            return None
        _, flows, known = current
        c = context(flows, known, 1., self.factors)
        hot = onehot(np.asarray(candidates)[:, :9], self.factors)
        a = np.concatenate([hot.mean(1), (hot * np.linspace(-1, 1, hot.shape[1])[None, :, None]).mean(1)], 1)
        weights, self.choice_seen = self.version
        prediction = flows[-1] + c @ weights[:len(c)] + a @ weights[len(c):]
        self.costs = ((prediction - self.goals[body]) ** 2).mean(1)
        return int(self.costs.argmin())

    def steer(self, body, tick, candidates, explore=0., rng=None):
        with self.lock:
            active = self.target(body, tick)
            choice = self.choose(body, tick, candidates)
            greedy = choice
            randomized = bool(choice is not None and explore and rng.random() < explore)
            if randomized:
                choice = int(rng.integers(len(candidates)))
            if choice is not None and self.report is not None:
                self.report("motion_choices.jsonl", {"t": tick, "body": body, "goal_id": active["index"],
                    "goal": self.goals[body].tolist(), "goal_start": active["start"], "choice": choice,
                    "costs": self.costs.tolist(), "greedy": greedy, "randomized": randomized,
                    "staged": self.stream.current[body][2][-1].tolist(),
                    "pad": candidates[choice, 0].tolist(), "candidates": candidates[:, :9].tolist(), "seen": self.choice_seen})
            return choice

    def state(self):
        self.update()
        with self.lock:
            control = copy.deepcopy(self.control)
            goals = copy.deepcopy(self.goals)
        return {"model": self.model.state(), "data": self.data.state() if hasattr(self.data, "state") else copy.deepcopy(self.data),
                "batch": copy.deepcopy(self.batch), "rng": copy.deepcopy(self.rng.bit_generator.state),
                "trace": copy.deepcopy(self.trace), "control": control, "goals": goals,
                "boundary_censored": sum(map(len, self.stream.pending))}
