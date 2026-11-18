import fcntl
import hashlib
import json
import math
import os
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from couch.agent.propose import LAGS, Continuation, features


FIELDS = (("i1", (15, 20, 64)), ("<f2", (768,)), ("?", ()), ("<f4", ()), ("?", ()))
FRAME_BYTES = sum(np.dtype(dtype).itemsize * math.prod(shape) for dtype, shape in FIELDS)
STAMP_BYTES = 24


class Entry(NamedTuple):
    actor: str
    body: int
    life: int
    start: int
    length: int
    score: float
    generation: int
    digest: str


@dataclass(eq=False, frozen=True)
class Life:
    uid: str
    entry: Entry
    tokens: torch.Tensor
    views: torch.Tensor
    new: torch.Tensor
    pay: torch.Tensor
    stop: np.ndarray


@dataclass(eq=False, frozen=True)
class GoalRef:
    donor: Life
    row: int

    @property
    def uid(self):
        return self.donor.uid

    @property
    def actor(self):
        return self.donor.entry.actor

    @property
    def body(self):
        return self.donor.entry.body

    @property
    def life(self):
        return self.donor.entry.life

    @property
    def generation(self):
        return self.donor.entry.generation

    @property
    def tick(self):
        return self.donor.entry.start + self.row

    @property
    def tokens(self):
        return self.donor.tokens[self.row]

    @property
    def view(self):
        return self.donor.views[self.row]

    def advance(self, ticks):
        row = self.row + int(ticks)
        return GoalRef(self.donor, row) if self.row < row < self.donor.stop[self.row] else None

    def continuation(self):
        end = min(int(self.donor.stop[self.row]), self.row + 1 + LAGS[-1])
        tail = slice(self.row + 1, end)
        return Continuation(self.body, 0, self.tokens, self.view, self.donor.views[tail], self.donor.new[tail])


class Snapshot:
    def __init__(self, uid, generation, lives, device):
        self.uid, self.generation, self.lives, self.device = uid, generation, tuple(lives), device
        self.offsets = np.r_[0, np.cumsum([v.entry.length for v in lives], dtype=np.int64)]
        self.views = torch.cat([v.views for v in lives]) if lives else torch.empty((0, 768), dtype=torch.float16, device=device)
        remaining = [v.stop - np.arange(v.entry.length) - 1 for v in lives]
        self.remaining = torch.as_tensor(np.concatenate(remaining) if lives else np.empty(0, np.int64), device=device)

    @torch.no_grad()
    def ahead(self, here, match, apart, ahead, rng, limit=16, exclude=None):
        low, high = ahead
        if not 0 < low <= high or limit < 0:
            raise ValueError("expected positive forward span and nonnegative candidate limit")
        if not self.lives or not limit:
            return []
        mask = (self.views @ here.to(self.views) >= match) & (self.remaining >= low)
        if exclude is not None:
            for j, v in enumerate(self.lives):
                if v.entry[:3] == (str(exclude[0]), *exclude[1:]):
                    mask[self.offsets[j]:self.offsets[j+1]] = False
        hits = mask.nonzero().flatten()
        idx = rng.choice(len(hits), size=min(limit, len(hits)), replace=False)
        starts = hits[torch.as_tensor(idx, device=self.device)].cpu().numpy()
        refs = {}
        for start in starts:
            j = int(np.searchsorted(self.offsets, start, side="right") - 1)
            donor, row = self.lives[j], int(start - self.offsets[j])
            last = int(donor.stop[row]) - row - 1
            goal = row + int(rng.integers(low, min(last, high) + 1))
            refs[j, goal] = GoalRef(donor, goal)
        if not refs:
            return []
        distinct = torch.stack([ref.view for ref in refs.values()]).float() @ here.float() < apart
        return [ref for ref, keep in zip(refs.values(), distinct.tolist()) if keep]

    @staticmethod
    def choose(proposer, here, refs):
        options = [ref.continuation() for ref in refs]
        chosen = proposer.choose(1 + LAGS[-1], here, options)
        return next((ref for ref, option in zip(refs, options) if option is chosen), None)


class Bank:
    def __init__(self, path, max_lives, max_bytes, max_life_bytes=None):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.max_lives, self.max_bytes = int(max_lives), int(max_bytes)
        if not 1 <= self.max_lives <= 2**31 - 1 or not 0 < self.max_bytes < 2**63:
            raise ValueError("invalid bank limits")
        self.block = os.statvfs(self.path).f_frsize
        self.meta_limit = self._alloc(512 + 512 * self.max_lives)
        usable = self.max_bytes - 2 * self.meta_limit - self._alloc(4096 + 128 * (self.max_lives + 6))
        reserve = usable // (self.max_lives + 1) if max_life_bytes is None else int(max_life_bytes)
        self.max_life_bytes = reserve // self.block * self.block
        self.keep_bytes = (usable - self.max_life_bytes) // self.block * self.block
        self.max_frames = (self.max_life_bytes - 2 * STAMP_BYTES) // FRAME_BYTES
        if self.max_frames < 2 or self.max_life_bytes > self.keep_bytes:
            raise ValueError("bank needs staging space for at least two frames and a matching committed life")
        self.limits = [self.max_lives, self.max_bytes, self.max_life_bytes]
        with self._lock(True):
            if not (self.path / "bank.json").is_file():
                self._publish(uuid.uuid4().hex, 0, [])
            _, _, entries = self._state()
            self._clean(entries)

    def _alloc(self, size):
        return (size + self.block - 1) // self.block * self.block

    @contextmanager
    def _lock(self, write):
        with (self.path / "bank.lock").open("a+b") as f:
            fcntl.flock(f, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            yield

    def _state(self):
        state = json.loads((self.path / "bank.json").read_bytes())
        if state["format"] != 1 or state["limits"] != self.limits:
            raise ValueError("bank format or limits differ from existing directory")
        return state["uid"], state["generation"], [Entry(*e) for e in state["lives"]]

    def _file(self, entry):
        return self.path / f"bank-life-{entry.generation}.bin"

    def _size(self, length):
        return self._alloc(length * FRAME_BYTES + 2 * STAMP_BYTES)

    def _clean(self, entries):
        keep = {self._file(e) for e in entries}
        for f in self.path.glob("bank-life-*.bin"):
            if f not in keep:
                f.unlink()
        for name in ("bank-life.next", "bank-index.next"):
            (self.path / name).unlink(missing_ok=True)

    def _publish(self, uid, gen, entries):
        data = json.dumps(dict(format=1, uid=uid, generation=gen, limits=self.limits, lives=entries),
                          separators=(",", ":"), ensure_ascii=False).encode()
        if len(data) > self.meta_limit:
            raise ValueError("bank metadata exceeds its reserved allocation")
        tmp = self.path / "bank-index.next"
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path / "bank.json")
        self._sync()

    def _sync(self):
        fd = os.open(self.path, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def offer(self, actor, body, life, start, tokens, views, new, pay, score, valid=None):
        actor, body, life, start, score = str(actor), int(body), int(life), int(start), float(score)
        if not actor or len(actor.encode()) > 128 or not actor.isprintable() or not math.isfinite(score):
            raise ValueError("invalid donor identity or score")
        n = len(tokens)
        if min(body, life, start) < 0 or max(body, life, start + n) >= 2**63:
            raise ValueError("invalid body, life or absolute tick")
        if n < 2 or n > self.max_frames:
            return False
        arrays = []
        for a, (dtype, shape) in zip((tokens, views, new, pay, np.ones(n, bool) if valid is None else valid), FIELDS):
            if isinstance(a, torch.Tensor):
                a = a.detach().cpu().numpy()
            a = np.asarray(a)
            if a.shape != (n, *shape) or not np.can_cast(a.dtype, dtype, casting="same_kind"):
                raise ValueError("bad bank field shape or dtype")
            if shape and a.dtype != np.dtype(dtype):
                raise ValueError("expected int8 tokens and float16 views")
            arrays.append(np.array(a, dtype=dtype, copy=True, order="C"))
        if not (arrays[-1][:-1] & arrays[-1][1:]).any():
            return False
        if not np.isfinite(arrays[1]).all() or not np.isfinite(arrays[3]).all():
            raise ValueError("nonfinite views or pay")
        h = hashlib.blake2b(digest_size=16)
        for a in arrays:
            h.update(a)
        with self._lock(True):
            uid, gen, old = self._state()
            self._clean(old)
            item = Entry(actor, body, life, start, n, score, gen + 1, h.hexdigest())
            for e in old:
                if item[:3] == e[:3]:
                    if e.start != start or e.digest != item.digest or e.score != score:
                        raise ValueError("a published donor life is immutable; use a distinct actor incarnation")
                    return False
            keep, used = [], 0
            for e in sorted([*old, item], key=lambda e: (-e.score, e.digest, *e[:4])):
                cost = self._size(e.length)
                if len(keep) < self.max_lives and used + cost <= self.keep_bytes:
                    keep.append(e)
                    used += cost
            if item not in keep:
                return False
            stamp = bytes.fromhex(uid) + item.generation.to_bytes(8, "little")
            tmp = self.path / "bank-life.next"
            with tmp.open("wb") as f:
                f.write(stamp)
                for a in arrays:
                    f.write(a)
                f.write(stamp)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self._file(item))
            self._sync()
            self._publish(uid, item.generation, keep)
            self._clean(keep)
            return True

    def _read(self, uid, entry):
        stamp = bytes.fromhex(uid) + entry.generation.to_bytes(8, "little")
        h, arrays = hashlib.blake2b(digest_size=16), []
        with self._file(entry).open("rb") as f:
            if f.read(STAMP_BYTES) != stamp:
                raise IOError("stale bank life generation")
            for dtype, shape in FIELDS:
                a = np.fromfile(f, dtype=dtype, count=entry.length * math.prod(shape)).reshape(entry.length, *shape)
                h.update(a)
                arrays.append(a)
            if f.read(STAMP_BYTES + 1) != stamp or h.hexdigest() != entry.digest:
                raise IOError("invalid bank life payload or generation")
        return arrays

    def snapshot(self, device="cpu", previous=None):
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        with self._lock(False):
            uid, gen, entries = self._state()
            cached = {}
            if previous is not None and previous.uid == uid and previous.device == dev:
                if previous.generation == gen:
                    return previous
                cached = {v.entry: v for v in previous.lives}
            data = {e: self._read(uid, e) for e in entries if e not in cached}
        for e, (tok, vw, new, pay, valid) in data.items():
            stop = np.minimum.accumulate(np.where(valid, e.length, np.arange(e.length))[::-1])[::-1].copy()
            cached[e] = Life(uid, e, *(torch.as_tensor(a, device=dev) for a in (tok, vw, new, pay)), stop)
        return Snapshot(uid, gen, [cached[e] for e in entries], dev)


@torch.inference_mode()
def score_life(proposer, tokens, views, new, receiver_views, *, valid=None, ahead=(12, 36), match=.85, apart=.804):
    device = proposer.center.device
    tok = torch.as_tensor(tokens)
    vw = torch.as_tensor(views, device=device)
    probes = torch.as_tensor(receiver_views, device=device)
    flags = torch.as_tensor(new, dtype=torch.bool, device=device)
    n = len(vw)
    lo, hi = ahead
    if tok.shape != (n, 15, 20, 64) or vw.shape != (n, 768) or flags.shape != (n,):
        raise ValueError("unaligned life fields")
    if probes.ndim != 2 or probes.shape[1] != 768 or not len(probes) or not 0 < lo <= hi:
        raise ValueError("expected receiver views and a positive range of forward offsets")
    ok = torch.ones(n, dtype=torch.bool, device=device) if valid is None else torch.as_tensor(valid, dtype=torch.bool, device=device)
    if ok.shape != (n,):
        raise ValueError("expected one validity flag per donor observation")
    if n <= lo:
        return 0.0
    with torch.autocast(device_type=device.type, enabled=False):
        vw = torch.where(ok[:, None], vw, 0).half()
        bad = torch.cat((ok.new_zeros(1, dtype=torch.long), (~ok).long().cumsum(0)))
        lags = torch.tensor(LAGS, device=device)
        offsets = torch.arange(lo, min(hi, n-1)+1, device=device)
        starts = torch.arange(n-lo, device=device)
        eligible = (bad[starts+lo+1] == bad[starts])
        pooled = torch.cat([batch.mean((1, 2), dtype=torch.float32).to(device) for batch in tok.split(256)])
        total = torch.zeros((), device=device)
        for here in probes:
            sim = vw @ here.to(vw)
            hits = starts[eligible & (sim[starts] >= match)]
            if len(hits) > 16:
                hits = hits[(2*torch.arange(16, device=device)+1)*len(hits)//32]
            if not len(hits):
                continue
            ends = hits[:, None] + offsets
            g = ends.clamp(max=n-1)
            legal = (ends < n) & (bad[g+1] == bad[hits, None])
            g = g[legal].unique()
            g = g[(vw[g].float() @ here.float()) < apart]
            if not len(g):
                continue
            best = total.new_zeros(())
            for rows in g.split(256):
                after = rows[:, None] + lags
                tail = after.clamp(max=n-1)
                mask = (after < n) & (bad[tail+1] == bad[rows+1, None])
                x = features(here[None], vw[rows], pooled[rows], vw[tail], flags[tail], mask)
                best = torch.maximum(best, proposer(x).amax())
            total += best
        return float(total / len(probes))
