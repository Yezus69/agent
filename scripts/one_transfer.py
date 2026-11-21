import argparse
import bisect
import hashlib
import io
import json
from pathlib import Path

import numpy as np


def normalized(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-6)


def read_clips(data, stride):
    arrays = np.stack((data["left"], data["right"]), axis=1)
    widths = np.asarray(data["ticks"])
    widths = np.broadcast_to(widths[:, None] if widths.ndim == 1 else widths, arrays.shape[:2])
    if arrays.ndim != 3 or arrays.shape[1:] != (2, 3) or not np.issubdtype(arrays.dtype, np.integer) or not np.issubdtype(widths.dtype, np.integer):
        raise ValueError("expected two integer (tape, tick, body) coordinates and integer durations per pair")
    if np.any(arrays[..., 0] < 0) or np.any(arrays[..., 0] >= len(data["tapes"])):
        raise ValueError("unknown tape")
    views, bodies = None, np.empty(arrays.shape[:2], object)
    valid = np.zeros(arrays.shape[:2], bool)
    signatures, tape_ids = set(), []
    for j, name in enumerate(data["tapes"]):
        path = Path(name)
        meta = json.loads((path / "meta.json").read_text())["meta"]
        if "tape_ids" in data and (len(data["tape_ids"]) != len(data["tapes"]) or meta["id"] != data["tape_ids"][j]):
            raise ValueError(f"recording identity changed at {path}")
        tape_ids.append(meta["id"])
        signatures.add(meta["eyes"])
        load = lambda k: np.load(path / (k + ".npy"), mmap_mode="r")
        e, head, lid, fresh, ok, cut = (load(k) for k in ("e", "head", "lid", "fresh", "ok", "cut"))
        if views is None:
            views = np.zeros((*arrays.shape[:2], 4, e.shape[-1]), np.float32)
        idx, side = np.where(arrays[..., 0] == j)
        t, b = arrays[idx, side, 1:].T
        if np.any(b < 0) or np.any(b >= e.shape[1]):
            raise ValueError("unknown replay body")
        bodies[idx, side] = [f"{meta['id']}/{v}" for v in b]
        first = t // stride * stride
        stop = t + widths[idx, side]
        last = stop // stride * stride
        sample = first[:, None] + np.rint((last - first)[:, None] / stride * np.array([0, .25, .625, 1])).astype(np.int64) * stride
        ready = np.minimum(head[0], head[1:][b]) if len(head) > 1 else head[0]
        bounds = (first >= max(0, int(head[0]) - len(e) + 1)) & (stop < ready) & (last > t)
        for k in np.flatnonzero(bounds & fresh[t % len(e), b]):
            rows = np.arange(first[k], stop[k] + 1) % len(e)
            person = b[k]
            if ok[rows[:-1], person].all() and not cut[rows[:-1], person].any() and np.all(lid[rows, person] == lid[rows[0], person]):
                views[idx[k], side[k]] = e[sample[k] % len(e), person]
                valid[idx[k], side[k]] = True
        valid[idx, side] &= first >= max(0, int(head[0]) - len(e) + 1)
        current = json.loads((path / "meta.json").read_text())["meta"]
        if (current["id"], current["eyes"]) != (meta["id"], meta["eyes"]):
            raise ValueError(f"recording replaced while reading {path}")
    return views, bodies, valid.all(1), signatures, tape_ids


def features(clips):
    baseline = clips[:, :, :1]
    return normalized(clips), normalized(clips[:, :, 1:] - baseline)


def comparison(ref, query):
    x, dx = ref
    y, dy = query
    parts = []
    support = []
    for side in range(2):
        branch = []
        near = []
        for other in range(2):
            start = y[:, side, 0] @ x[:, other, 0].T
            near.append(start)
            sim = 2 * start
            for i, weight in enumerate((.6, 1., 1.4)):
                sim += weight * (y[:, side, i + 1] @ x[:, other, i + 1].T)
                sim += (weight / 3) * (dy[:, side, i] @ dx[:, other, i].T)
            branch.append(np.exp(sim - 6))
        parts.append(branch[0] - branch[1])
        support.append(np.maximum(near[0], near[1]))
    return parts[0] - parts[1], support


def body_ticks(value, n):
    ticks = np.asarray(value)
    if not np.issubdtype(ticks.dtype, np.integer) or ticks.shape not in ((), (n,)) or np.any(ticks < 0):
        raise ValueError("expected nonnegative integer replay bounds per body")
    return np.broadcast_to(ticks, (n,)).astype(np.int64)


def mine(tapes, bank, scenes, signature, seconds, stride, minimum=None, settled=None):
    rng = np.random.default_rng(4109)
    labels = np.repeat(scenes, 2)
    samples, starts, ends, groups = [], [], [], []
    paths, tape_ids, windows = [], [], {}
    for tape in tapes:
        path = Path(getattr(tape, "path", tape)).resolve()
        meta = json.loads((path / "meta.json").read_text())["meta"]
        key = meta["id"]
        if hasattr(tape, "key") and tape.key != key:
            raise ValueError(f"recording replaced at {path}")
        if key in windows or (settled is not None and key not in settled):
            continue
        j = len(paths)
        paths.append(str(path))
        tape_ids.append(key)
        if meta["eyes"] != signature:
            raise ValueError(f"visual encoder mismatch in {path}")
        read = lambda k: np.load(path / (k + ".npy"), mmap_mode="r")
        head, e, fresh = read("head").copy(), read("e"), read("fresh")
        ready = np.minimum(head[0], head[1:]) if len(head) > 1 else np.full(e.shape[1], head[0])
        floor = body_ticks(minimum.get(key, 0) if minimum is not None else 0, e.shape[1])
        ceiling = body_ticks(settled[key], e.shape[1]) if settled is not None else ready
        if np.any(ceiling > ready):
            raise ValueError(f"snapshot is ahead of settled replay at {path}")
        oldest = max(0, int(head[0]) - len(e) + stride)
        lo = max(oldest, int(floor.min()))
        hi = ceiling - seconds * 10
        windows[key] = [floor.tolist(), ceiling.tolist()]
        if hi.max() <= lo:
            continue
        t = rng.integers(lo, hi.max(), size=100000)
        b = rng.integers(e.shape[1], size=len(t))
        t, b = np.divmod(np.unique(t * e.shape[1] + b), e.shape[1])
        good = np.flatnonzero((t // stride * stride >= floor[b]) & (t < hi[b]) & fresh[t % len(e), b])
        for chunk in np.array_split(good, max(1, (len(good) + 1023) // 1024)):
            u, v = t[chunk], b[chunk]
            if not len(u):
                continue
            first = u // stride * stride
            x = normalized(e[first % len(e), v].astype(np.float32))
            place = labels[(x @ bank.T).argmax(1)]
            samples.append(np.column_stack((np.full_like(u, j), u, v)))
            starts.append(x.astype(np.float16))
            ends.append(normalized(e[((u + seconds * 10) // stride * stride) % len(e), v].astype(np.float32)).astype(np.float16))
            groups.append(place)
        if json.loads((path / "meta.json").read_text())["meta"]["id"] != key:
            raise ValueError(f"recording replaced while mining {path}")
    if not samples:
        empty = np.empty((0, 3), dtype=np.int64)
        return dict(tapes=np.asarray(paths, dtype=str), tape_ids=tape_ids, left=empty, right=empty.copy(), ticks=np.empty(0, np.int64),
                    cluster=np.empty(0, np.int64), windows=windows)
    rows, start, end, group = map(np.concatenate, (samples, starts, ends, groups))
    left, right = [], []
    for g in np.unique(group):
        ix = np.flatnonzero(group == g)
        ix = rng.choice(ix, min(1500, len(ix)), replace=False)
        x, y = start[ix].astype(np.float32), end[ix].astype(np.float32)
        sim = x @ x.T
        j, t, b = rows[ix].T
        overlap = (j[:, None] == j) & (b[:, None] == b) & (abs(t[:, None] - t) <= seconds * 10)
        sim[overlap] = -1
        k = min(8, len(ix))
        nn = np.argpartition(sim, -k, axis=1)[:, -k:]
        v = np.arange(len(ix))
        score = sim[v[:, None], nn].clip(0) ** 4 * (1 - (y[:, None] * y[nn]).sum(-1))
        best = nn[v, score.argmax(1)]
        keep = np.argsort(-score.max(1))[:128]
        keep = keep[score[keep].max(1) > 0]
        left.extend(ix[keep])
        right.extend(ix[best[keep]])
    left, right = np.asarray(left, dtype=int), np.asarray(right, dtype=int)
    return dict(tapes=np.asarray(paths, dtype=str), tape_ids=tape_ids, left=rows[left], right=rows[right], ticks=np.full(len(left), seconds * 10), cluster=group[left], windows=windows)


class ReviewedBank:
    def __init__(self, examples, stride=10, confidence=.9):
        if stride <= 0 or not 0 < confidence < 1:
            raise ValueError("expected a positive capture stride and a confidence quantile between zero and one")
        self.stride = stride
        raw = Path(examples).read_bytes()
        self.examples_sha256 = hashlib.sha256(raw).hexdigest()
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            source = dict(f)
        ref, bodies, good, sig, source_ids = read_clips(source, stride)
        self.anchor_tapes = {key: str(Path(path).resolve()) for key, path in zip(source_ids, source["tapes"], strict=True)
                             if all((Path(path) / f"{field}.npy").is_file() for field in ("h", "pad", "e", "sc", "first", "m"))}
        labels = np.asarray(source["adv"])
        if len(sig) != 1 or not np.isfinite(labels).all() or not np.any(good & (labels != 0)):
            raise ValueError("need checked preferences from one encoder on valid continuations")
        labels = np.sign(labels[good])
        ids = np.asarray(source.get("id", np.arange(len(good))))[good]
        bodies = bodies[good]
        scenes = source["cluster"][good]
        ref = features(ref[good])
        self.reference, self.bodies, self.scenes, self.ids, self.signature = ref, bodies, scenes, ids, next(iter(sig))
        self.starts = ref[0][:, :, 0].reshape(-1, ref[0].shape[-1])
        K, supports = comparison(ref, ref)
        same_body = (bodies[:, None, :, None] == bodies[None, :, None, :]).any((2, 3))
        cv = np.zeros(len(labels))
        distance = np.zeros(len(labels))
        self.kernel, self.labels = K, labels
        for i in range(len(labels)):
            mask = ~same_body[i] & (scenes != scenes[i])
            if np.any(mask):
                cv[i] = K[i, mask] @ self.solution(mask)
                distance[i] = min(s[i, mask].max() for s in supports)
        self.cutoff = np.quantile(np.abs(cv), confidence)
        self.nearest = np.quantile(distance, .10)
        similarity = (ref[0][:, 0, 0] * ref[0][:, 1, 0]).sum(-1)
        self.matched = np.quantile(similarity, .1)
        self.fitted = self.solution(np.ones(len(labels), bool))

    def solution(self, mask):
        rows = np.flatnonzero(mask)
        m = self.kernel[np.ix_(rows, rows)].astype(np.float64)
        m.flat[::len(rows) + 1] += 1
        return np.linalg.solve(m, self.labels[rows])

    def from_tapes(self, tapes, *, minimum=None, settled=None, seconds=8, limit=1000, retain_source=False):
        if seconds <= 0:
            raise ValueError("expected a positive continuation duration")
        target = mine(tapes, self.starts, self.scenes, self.signature, seconds, self.stride, minimum, settled)
        fingerprint = hashlib.sha256(np.column_stack((target["left"], target["right"], target["cluster"], target["ticks"])).tobytes()).hexdigest()
        pairs = self.score(target, limit, fingerprint)
        if retain_source:
            extra = [k for k in self.anchor_tapes if k not in pairs["tape_ids"]]
            pairs["tapes"] = [*pairs["tapes"], *(self.anchor_tapes[k] for k in extra)]
            pairs["tape_ids"] = [*pairs["tape_ids"], *extra]
        return pairs

    def score(self, target, limit, fingerprint):
        if limit <= 0:
            raise ValueError("expected a positive pair limit")
        trial, play, allowed, signatures, tape_ids = read_clips(target, self.stride)
        if signatures and signatures != {self.signature}:
            raise ValueError("the recordings use different visual encoders")
        rows, scores, context, examples, prior = [], [], [], [], []
        for part in np.array_split(np.flatnonzero(allowed), max(1, (allowed.sum() + 255) // 256)):
            if not len(part):
                continue
            query = features(trial[part])
            pred, sims = comparison(self.reference, query)
            clamp = np.repeat(trial[part, :, :1], 4, axis=2)
            initial, _ = comparison(self.reference, features(clamp))
            pair_sim = (query[0][:, 0, 0] * query[0][:, 1, 0]).sum(-1)
            masks = ~(self.bodies[None, :, :, None] == play[part, None, None, :]).any((2, 3))
            for mask in np.unique(masks, axis=0):
                if not mask.any():
                    continue
                loc = np.flatnonzero((masks == mask).all(1))
                fitted = self.fitted if mask.all() else self.solution(mask)
                evidence = pred[np.ix_(loc, mask)] * fitted
                before = initial[np.ix_(loc, mask)] @ fitted
                score = evidence.sum(1)
                close = np.minimum(*(s[np.ix_(loc, mask)].max(1) for s in sims))
                keep = (np.abs(score) >= self.cutoff) & (np.abs(before) < self.cutoff) & (close >= self.nearest) & (pair_sim[loc] >= self.matched)
                if keep.any():
                    rows.extend(part[loc[keep]])
                    scores.extend(score[keep])
                    prior.extend(before[keep])
                    context.extend(close[keep])
                    examples.extend(self.ids[mask][np.argmax(np.abs(evidence[keep]), axis=1)])
        idx = np.array(rows, dtype=int)
        scores, prior, context = map(np.asarray, (scores, prior, context))
        examples = np.asarray(examples, dtype=self.ids.dtype)
        widths = np.asarray(target["ticks"])
        widths = np.broadcast_to(widths[:, None] if widths.ndim == 1 else widths, (len(allowed), 2))[idx]
        starts = np.stack((target["left"][idx, 1], target["right"][idx, 1]), 1)
        widths = widths - (starts + widths) % self.stride
        keep, used = [], {}
        for k in np.argsort(-abs(scores), kind="stable"):
            intervals = []
            for side, who in enumerate(play[idx[k]]):
                start = starts[k, side]
                stop = start + widths[k, side]
                taken = used.setdefault(who, [])
                at = bisect.bisect_left(taken, (start, stop))
                if (at and taken[at - 1][1] > start) or (at < len(taken) and taken[at][0] < stop):
                    break
                intervals.append((taken, (start, stop)))
            if len(intervals) == 2 and (play[idx[k], 0] != play[idx[k], 1] or
                                        intervals[0][1][1] <= intervals[1][1][0] or intervals[1][1][1] <= intervals[0][1][0]):
                for taken, interval in intervals:
                    bisect.insort(taken, interval)
                keep.append(k)
            if len(keep) == limit:
                break
        kept = np.array(keep, dtype=int)
        idx, widths = idx[kept], widths[kept]
        return dict(tapes=target["tapes"], tape_ids=tape_ids, left=target["left"][idx], right=target["right"][idx], ticks=widths,
                    adv=scores[kept], start_score=prior[kept], context=context[kept], strongest_example_id=examples[kept], candidate_id=idx,
                    examples_sha256=self.examples_sha256, candidates_sha256=fingerprint, valid_candidates=int(allowed.sum()),
                    confidence_cutoff=self.cutoff, context_cutoff=self.nearest, pair_cutoff=self.matched,
                    **({"cluster": target["cluster"][idx]} if "cluster" in target else {}),
                    **({"windows_json": json.dumps(target["windows"], sort_keys=True)} if "windows" in target else {}))


def main():
    ap = argparse.ArgumentParser(description="Transfer reviewed preferences between recorded continuations of One's own play")
    for k in ("examples", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--candidates", type=Path)
    group.add_argument("--tapes", nargs="+", type=Path)
    ap.add_argument("--seconds", type=int, default=8)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--confidence", type=float, default=.9)
    ap.add_argument("--limit", type=int, default=1000)
    a = ap.parse_args()
    if a.out.exists() or not 0 < a.confidence < 1 or a.stride <= 0 or a.limit <= 0 or a.seconds <= 0:
        ap.error("supply a new output path, a positive pair limit and capture stride, and a confidence quantile between zero and one")
    bank = ReviewedBank(a.examples, a.stride, a.confidence)
    if a.candidates:
        raw = a.candidates.read_bytes()
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            pairs = bank.score(dict(data), a.limit, hashlib.sha256(raw).hexdigest())
    else:
        pairs = bank.from_tapes(a.tapes, seconds=a.seconds, limit=a.limit)
    with a.out.open("xb") as f:
        np.savez(f, **pairs)
    print(json.dumps(dict(examples=len(bank.labels), valid_candidates=pairs["valid_candidates"], transferred=len(pairs["adv"]),
                          cutoff=float(bank.cutoff), context=float(bank.nearest), matched=float(bank.matched))))


if __name__ == "__main__":
    main()
