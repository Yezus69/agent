import json
from pathlib import Path

import numpy as np

STATS = np.dtype(
    [
        ("n", "i4"),
        ("attempts", "i4"),
        ("successes", "i4"),
        ("duration", "f4"),
        ("r_root", "f4"),
        ("type", "i2"),
        ("success", "i2"),
    ]
)


def unit(v):
    v = np.asarray(v, np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-8)


class SchemaTable:
    def __init__(self, cfg_schemas):
        self.max, self.merge_cos = cfg_schemas["max"], cfg_schemas["merge_cos"]
        self.c = np.zeros((self.max, 256), np.float32)
        self.ids = np.full(self.max, -1, np.int64)
        self.used = np.zeros(self.max, np.int64)
        self.stats = np.zeros(self.max, STATS)
        self.text, self.args, self.next_id, self.clock = {}, {}, 1, 0

    def _row(self, id_):
        return int(np.flatnonzero(self.ids == id_)[0])

    def _touch(self, r):
        self.clock += 1
        self.used[r] = self.clock

    def assign(self, e_g, text, type_=-1, success=-1, args=()):
        e, alive = unit(e_g), np.flatnonzero(self.ids >= 0)
        if len(alive):
            cos = self.c[alive] @ e
            j = int(cos.argmax())
            if cos[j] > self.merge_cos:
                r = int(alive[j])
                n = int(self.stats["n"][r])
                self.c[r] = unit(self.c[r] * n + e)
                self.stats["n"][r] = n + 1
                return self._note(r, type_, success, args)
        r = int(np.flatnonzero(self.ids < 0)[0]) if len(alive) < self.max else int(self.used.argmin())
        if self.ids[r] >= 0:
            self.text.pop(int(self.ids[r]), None)
            self.args.pop(int(self.ids[r]), None)
        self.ids[r], self.c[r], self.stats[r] = self.next_id, e, 0
        self.stats["n"][r], self.text[self.next_id] = 1, text
        self.next_id += 1
        return self._note(r, type_, success, args)

    def _note(self, r, type_, success, args):
        id_ = int(self.ids[r])
        if type_ >= 0:
            self.stats["type"][r], self.stats["success"][r], self.args[id_] = type_, success, tuple(args)
        self._touch(r)
        return id_

    def update(self, id_, outcome, duration_s, r_root):
        r, s = self._row(id_), self.stats
        s["attempts"][r] += 1
        s["successes"][r] += outcome in ("success", 0)
        n = s["attempts"][r]
        s["duration"][r] += (duration_s - s["duration"][r]) / n
        s["r_root"][r] += (r_root - s["r_root"][r]) / n
        self._touch(r)

    def observe(self, attempts, root_ticks, hz, t):
        old, roots = self.stats.copy(), np.sort(np.asarray(root_ticks, np.int64))
        roots = roots[roots <= t]
        for r in np.flatnonzero(self.ids >= 0):
            a = attempts[
                (attempts["schema_id"] == self.ids[r])
                & (attempts["t_end"] >= attempts["t_start"])
                & (attempts["t_end"] <= t)
                & (attempts["outcome"] >= 0)
            ]
            self.stats["attempts"][r] = len(a)
            self.stats["successes"][r] = np.count_nonzero(a["outcome"] == 0)
            self.stats["duration"][r] = np.mean((a["t_end"] - a["t_start"]) / hz) if len(a) else 0
            count = np.searchsorted(roots, a["t_end"] + 300 * hz, "right")
            count -= np.searchsorted(roots, a["t_start"], "left")
            self.stats["r_root"][r] = np.mean(count) if len(a) else 0
            if self.stats[r] != old[r]:
                self._touch(r)
        return not np.array_equal(old, self.stats)

    def nearest(self, e_g, k):
        alive = np.flatnonzero(self.ids >= 0)
        cos = self.c[alive] @ unit(e_g)
        order = np.argsort(-cos)[:k]
        return [(int(self.ids[alive[i]]), float(cos[i])) for i in order]

    def row(self, id_):
        r, s = self._row(id_), self.stats
        a = self.args.get(id_, ())
        return dict(
            text=self.text[id_],
            type=int(s["type"][r]),
            success=int(s["success"][r]),
            elem=a[0] if a else None,
            k=a[1] if a else None,
            attempts=int(s["attempts"][r]),
            successes=int(s["successes"][r]),
            mean_duration=float(s["duration"][r]),
            mean_r_root=float(s["r_root"][r]),
            last_args=a,
        )

    def save(self, path):
        from couch.runtime.publish import replace

        p = Path(path)
        meta = [self.next_id, self.clock]
        args = {k: list(v) for k, v in self.args.items()}
        payload = json.dumps({"text": self.text, "args": args})
        tmp = p.with_suffix(".tmp.npz")
        np.savez(tmp, c=self.c, ids=self.ids, used=self.used, stats=self.stats, meta=meta, payload=payload)
        replace(tmp, p.with_suffix(".npz"))
        tmp = p.with_suffix(".tmp")
        tmp.write_text(payload)
        replace(tmp, p.with_suffix(".json"))

    def load(self, path):
        p = Path(path)
        with np.load(p.with_suffix(".npz")) as z:
            self.c, self.ids, self.used, self.stats = z["c"], z["ids"], z["used"], z["stats"]
            self.next_id, self.clock = (int(v) for v in z["meta"])
            j = json.loads(str(z["payload"]) if "payload" in z else p.with_suffix(".json").read_text())
        self.text = {int(k): v for k, v in j["text"].items()}
        self.args = {int(k): tuple(v) for k, v in j["args"].items()}
        return self
