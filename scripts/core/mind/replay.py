"""Sequence replay with durable coverage of rare outcomes.

Each environment has a recent circular buffer, while stratified reservoirs
retain windows around counter, scene, and death events. Append-only shards and
atomic metadata make replay part of the resumable agent state.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

# Event kinds in the protected reservoir (u8; 0 = not a protected row).
EVENT_COUNTER = 1
EVENT_SCENE = 2
EVENT_DEATH = 3
EVENT_KINDS = {"counter": EVENT_COUNTER, "scene": EVENT_SCENE,
               "death": EVENT_DEATH}

#: Per-row fields, in storage order. Every field exists in the ring, in
#: every protected window, in every shard, and in every sample() batch.
_ROW_FIELDS = ("pixels", "goal_ref", "vec", "action", "reward", "base",
               "terminated", "truncated", "is_first", "scene", "source")

_SCHEMA = 2
_READABLE_SCHEMAS = {1, _SCHEMA}


def _atomic_savez(path: Path, **arrays) -> None:
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


class SequenceReplay:
    """Per-env transition rings + a stratified rare-event reservoir."""

    def __init__(self, n_envs: int, capacity: int, obs_size: int,
                 vec_dim: int, protected_capacity: int = 0,
                 out_dir=None, seed: int = 0,
                 protected_window: int = 64,
                 protected_fraction: float = 0.3,
                 protected_warmup: int = 32) -> None:
        self.n_envs = int(n_envs)
        self.capacity_per_env = int(capacity) // self.n_envs
        if self.capacity_per_env < 2:
            raise ValueError("capacity must give every env at least 2 rows")
        self.obs_size = int(obs_size)
        self.vec_dim = int(vec_dim)
        self.protected_window = int(protected_window)
        self.protected_fraction = float(protected_fraction)
        # Ramp protected sampling with the number of distinct windows so a
        # tiny reservoir cannot dominate early training.
        self.protected_warmup = max(1, int(protected_warmup))
        protected_per_env = int(protected_capacity) // self.n_envs
        # Cap counted in ROWS per stratum, stored as whole windows.
        self._stratum_cap = (protected_per_env // self.protected_window
                             if protected_per_env > 0 else 0)
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self._rng = np.random.default_rng(int(seed))  # reservoir decisions

        E, C, S, V = (self.n_envs, self.capacity_per_env, self.obs_size,
                      self.vec_dim)
        self.pixels = np.zeros((E, C, S, S, 3), dtype=np.uint8)
        self.goal_ref = np.zeros((E, C), dtype=np.int32)
        self.vec = np.zeros((E, C, V), dtype=np.float32)
        self.action = np.zeros((E, C, 5), dtype=np.int16)
        self.reward = np.zeros((E, C), dtype=np.float32)
        self.base = np.zeros((E, C), dtype=np.float32)
        self.terminated = np.zeros((E, C), dtype=bool)
        self.truncated = np.zeros((E, C), dtype=bool)
        self.is_first = np.zeros((E, C), dtype=bool)
        self.scene = np.zeros((E, C, 2), dtype=np.int32)
        self.source = np.zeros((E, C), dtype=np.uint8)

        self._total = [0] * E     # rows ever added, per env (abs cursor)
        self._flushed = [0] * E   # rows persisted to shards, per env
        self._shards = [0] * E    # shard files written, per env
        # env -> [[shard_idx, start, count], ...] for shards still on
        # disk: load() only ever needs the newest `capacity` rows, so
        # anything older is pruned instead of growing without bound.
        self._shard_spans: dict[int, list] = {e: [] for e in range(E)}
        # (event_kind, level) -> {"seen": int, "windows": [window dict]}
        self._strata: dict[tuple[int, int], dict] = {}

    # ------------------------------------------------------------------
    # writing
    # ------------------------------------------------------------------
    def add(self, env: int, *, pixels, goal_ref, vec, action, reward, base,
            terminated, truncated, is_first, scene, source) -> int:
        """Store one decision. Returns the ring slot written (0..C-1,
        wrapping), which the trainer mirrors into the HindsightRelabeler
        under the same (env, slot) address."""

        env = int(env)
        if not 0 <= env < self.n_envs:
            raise IndexError(f"env {env} out of range {self.n_envs}")
        S, V, C = self.obs_size, self.vec_dim, self.capacity_per_env
        pixels = np.asarray(pixels, dtype=np.uint8)
        if pixels.shape != (S, S, 3):
            raise ValueError(f"pixels must be ({S},{S},3), got {pixels.shape}")
        vec = np.asarray(vec, dtype=np.float32)
        if vec.shape != (V,):
            raise ValueError(f"vec must be ({V},), got {vec.shape}")
        action = np.asarray(action, dtype=np.int16)
        if action.shape != (5,):
            raise ValueError(f"action must be (5,), got {action.shape}")
        scene = np.asarray(scene, dtype=np.int32).reshape(-1)
        if scene.shape[0] < 2:
            raise ValueError("scene needs (level, area)")

        slot = self._total[env] % C
        self.pixels[env, slot] = pixels
        self.goal_ref[env, slot] = int(goal_ref)
        self.vec[env, slot] = vec
        self.action[env, slot] = action
        self.reward[env, slot] = float(reward)
        self.base[env, slot] = float(base)
        self.terminated[env, slot] = bool(terminated)
        self.truncated[env, slot] = bool(truncated)
        self.is_first[env, slot] = bool(is_first)
        self.scene[env, slot] = scene[:2]
        self.source[env, slot] = int(source)
        self._total[env] += 1
        return slot

    # ------------------------------------------------------------------
    # the protected reservoir
    # ------------------------------------------------------------------
    def _abs_of_slot(self, env: int, slot: int) -> int | None:
        """Newest absolute write index currently living at `slot`."""

        total = self._total[env]
        if total == 0 or slot >= total:
            return None
        C = self.capacity_per_env
        return slot + ((total - 1 - slot) // C) * C

    def _infer_kind(self, env: int, abs_event: int) -> int:
        """Best-effort event kind when the trainer does not pass one.

        Thresholds sit between the configured reward magnitudes
        (counter 50 > scene first-entry 15 > 0 > death -5, MindConfig):
        base >= 20 can only be a counter; a scene-id change against the
        previous row is a scene entry; everything else on a terminated
        step is a death.
        """

        C = self.capacity_per_env
        s = abs_event % C
        if float(self.base[env, s]) >= 20.0:
            return EVENT_COUNTER
        total = self._total[env]
        lo = total - min(total, C)
        if abs_event - 1 >= lo and not bool(self.is_first[env, s]):
            prev = (abs_event - 1) % C
            if not np.array_equal(self.scene[env, s], self.scene[env, prev]):
                return EVENT_SCENE
        return EVENT_DEATH

    def protect(self, env: int, slot: int, kind=None) -> bool:
        """Copy the window around (env, slot) into the reservoir.

        The window is length `protected_window`, placed so the event row
        sits in the SECOND HALF (all lead-up, some aftermath when it
        exists); when the event is the newest row the window is simply
        the last `protected_window` rows. Reservoir-sampled per
        (event_kind, level) stratum. Returns True when the window was
        stored (appended or replaced an older one).
        """

        if self._stratum_cap <= 0:
            return False
        env, slot = int(env), int(slot)
        C, L = self.capacity_per_env, self.protected_window
        if not 0 <= slot < C:
            raise ValueError(f"slot {slot} out of range {C}")
        abs_event = self._abs_of_slot(env, slot)
        if abs_event is None:
            return False
        total = self._total[env]
        filled = min(total, C)
        if filled < L:
            return False
        a_lo, a_hi = total - filled, total - L
        a = min(max(abs_event - (3 * L) // 4, a_lo), a_hi)
        p = abs_event - a
        if not 0 <= p < L:
            return False
        if kind is None:
            kind_i = self._infer_kind(env, abs_event)
        elif isinstance(kind, str):
            kind_i = EVENT_KINDS[kind]
        else:
            kind_i = int(kind)
        if kind_i not in (EVENT_COUNTER, EVENT_SCENE, EVENT_DEATH):
            raise ValueError(f"unknown event kind {kind!r}")

        slots = np.arange(a, a + L) % C
        window = {name: getattr(self, name)[env, slots].copy()
                  for name in _ROW_FIELDS}
        window["env"] = env
        window["kind"] = kind_i
        window["level"] = int(self.scene[env, abs_event % C, 0])
        window["event_index"] = p

        key = (kind_i, window["level"])
        stratum = self._strata.setdefault(key, {"seen": 0, "windows": []})
        stratum["seen"] += 1
        if len(stratum["windows"]) < self._stratum_cap:
            stratum["windows"].append(window)
            return True
        j = int(self._rng.integers(0, stratum["seen"]))
        if j < self._stratum_cap:
            stratum["windows"][j] = window
            return True
        return False

    def _draw_protected(self, rng: np.random.Generator) -> dict:
        """Draw one protected window with event and level stratification.

        Draw uniformly over populated event kinds, then their level strata,
        then windows. This preserves rare strata during both storage and use.
        """

        by_kind: dict[int, list] = {}
        for key in sorted(self._strata):
            windows = self._strata[key]["windows"]
            if windows:
                by_kind.setdefault(key[0], []).append(windows)
        kinds = sorted(by_kind)
        if not kinds:
            raise IndexError("protected reservoir is empty")
        kind = kinds[int(rng.integers(0, len(kinds)))]
        strata = by_kind[kind]
        windows = strata[int(rng.integers(0, len(strata)))]
        return windows[int(rng.integers(0, len(windows)))]

    @property
    def protected_size(self) -> int:
        return sum(len(s["windows"]) for s in self._strata.values())

    # ------------------------------------------------------------------
    # sampling
    # ------------------------------------------------------------------
    def protected_share(self) -> float:
        """The live protected draw rate: the configured fraction, ramped
        by how many DISTINCT windows the reservoir actually holds."""

        return self.protected_fraction * min(
            1.0, self.protected_size / self.protected_warmup)

    def sample(self, batch: int, length: int, rng: np.random.Generator) -> dict:
        """Contiguous windows of one env each, plus protected replays.

        Ring windows are drawn in ABSOLUTE write coordinates, over envs
        holding at least length+1 rows, so they can never overlap the
        write cursor or an unwritten slot; slot-space wraparound stays
        contiguous history. Each batch element is protected with prob
        `protected_fraction` (given the reservoir has anything at this
        length); protected rows return envs/rows == -1 and keep their
        stored rewards (no hindsight relabelling).
        """

        batch, length = int(batch), int(length)
        if length < 1:
            raise ValueError("length must be >= 1")
        C = self.capacity_per_env
        eligible = [e for e in range(self.n_envs)
                    if min(self._total[e], C) >= length + 1]
        prot_n = self.protected_size
        prot_ok = prot_n > 0 and self.protected_window >= length
        prot_share = self.protected_share()
        if not eligible and not prot_ok:
            raise ValueError("sample: no env holds length+1 rows and the "
                             "protected reservoir is empty")

        B, T, S, V = batch, length, self.obs_size, self.vec_dim
        out = {
            "envs": np.full(B, -1, dtype=np.int64),
            "rows": np.full((B, T), -1, dtype=np.int64),
            "protected": np.zeros(B, dtype=bool),
            "event_kind": np.zeros(B, dtype=np.uint8),
            "event_row": np.full(B, -1, dtype=np.int64),
            "pixels": np.zeros((B, T, S, S, 3), dtype=np.uint8),
            "goal_ref": np.zeros((B, T), dtype=np.int32),
            "vec": np.zeros((B, T, V), dtype=np.float32),
            "action": np.zeros((B, T, 5), dtype=np.int16),
            "reward": np.zeros((B, T), dtype=np.float32),
            "base": np.zeros((B, T), dtype=np.float32),
            "terminated": np.zeros((B, T), dtype=bool),
            "truncated": np.zeros((B, T), dtype=bool),
            "is_first": np.zeros((B, T), dtype=bool),
            "scene": np.zeros((B, T, 2), dtype=np.int32),
            "source": np.zeros((B, T), dtype=np.uint8),
        }
        tail = slice(self.protected_window - length, self.protected_window)
        for b in range(B):
            protected = prot_ok and (
                not eligible or float(rng.random()) < prot_share)
            if protected:
                window = self._draw_protected(rng)
                for name in _ROW_FIELDS:
                    out[name][b] = window[name][tail]
                out["protected"][b] = True
                out["event_kind"][b] = window["kind"]
                # Where the event row lands inside the returned slice
                # (-1 when a shorter slice cut it off).
                row = int(window["event_index"]) - (self.protected_window
                                                    - length)
                out["event_row"][b] = row if 0 <= row < length else -1
                continue
            e = eligible[int(rng.integers(0, len(eligible)))]
            total = self._total[e]
            filled = min(total, C)
            a = int(rng.integers(total - filled, total - length + 1))
            slots = np.arange(a, a + length) % C
            for name in _ROW_FIELDS:
                out[name][b] = getattr(self, name)[e, slots]
            out["envs"][b] = e
            out["rows"][b] = slots
        return out

    # ------------------------------------------------------------------
    # persistence (out_dir/replay/: append-only shards + atomic manifest)
    # ------------------------------------------------------------------
    def _replay_dir(self, out_dir) -> Path:
        root = Path(out_dir) if out_dir is not None else self.out_dir
        if root is None:
            raise ValueError("no out_dir configured for persistence")
        return root / "replay"

    def flush(self, out_dir=None) -> Path:
        """Append unflushed rows as one shard per env; rewrite the
        reservoir and the manifest atomically."""

        rdir = self._replay_dir(out_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        C = self.capacity_per_env
        for e in range(self.n_envs):
            total = self._total[e]
            if total <= self._flushed[e]:
                self._prune_shards(rdir, e)
                continue
            # Rows overwritten before flushing are gone; persist what remains.
            start = max(self._flushed[e], total - min(total, C))
            slots = np.arange(start, total) % C
            arrays = {name: getattr(self, name)[e, slots]
                      for name in _ROW_FIELDS}
            shard = rdir / f"env{e}-{self._shards[e]:06d}.npz"
            _atomic_savez(shard, start=np.int64(start), **arrays)
            self._shard_spans[e].append(
                [self._shards[e], int(start), int(total - start)])
            self._shards[e] += 1
            self._flushed[e] = total
            self._prune_shards(rdir, e)
        if self._stratum_cap > 0 and self.protected_size > 0:
            self._flush_protected(rdir)
        self._write_manifest(rdir)
        return rdir

    def _prune_shards(self, rdir: Path, env: int) -> None:
        """Delete shards whose rows all predate the restorable window.

        load() rebuilds at most `capacity` rows per env from the newest
        shards; a shard entirely older than that can never be read again
        and, at native scale, unbounded shards fill the disk mid-run.
        Only span-tracked shards are pruned, so legacy directories keep
        their files."""

        total = self._total[env]
        keep_from = total - min(total, self.capacity_per_env)
        kept = []
        for n, start, count in self._shard_spans.get(env, ()):
            if start + count <= keep_from:
                try:
                    (rdir / f"env{env}-{n:06d}.npz").unlink()
                except OSError:
                    kept.append([n, start, count])
            else:
                kept.append([n, start, count])
        self._shard_spans[env] = kept

    def _flush_protected(self, rdir: Path) -> None:
        windows = []
        for key in sorted(self._strata):
            windows.extend(self._strata[key]["windows"])
        arrays = {
            "env": np.array([w["env"] for w in windows], dtype=np.int64),
            "kind": np.array([w["kind"] for w in windows], dtype=np.uint8),
            "level": np.array([w["level"] for w in windows], dtype=np.int32),
            "event_index": np.array([w["event_index"] for w in windows],
                                    dtype=np.int32),
        }
        for name in _ROW_FIELDS:
            arrays[name] = np.stack([w[name] for w in windows])
        _atomic_savez(rdir / "protected.npz", **arrays)

    def _write_manifest(self, rdir: Path) -> None:
        payload = {
            "schema": _SCHEMA,
            "n_envs": self.n_envs,
            "capacity_per_env": self.capacity_per_env,
            "obs_size": self.obs_size,
            "vec_dim": self.vec_dim,
            "protected_window": self.protected_window,
            "cursors": [int(v) for v in self._flushed],
            "totals": {
                "added": [int(v) for v in self._total],
                "flushed": [int(v) for v in self._flushed],
                "shards": [int(v) for v in self._shards],
            },
            "shard_spans": {str(e): [[int(a), int(b), int(c)]
                                     for a, b, c in spans]
                            for e, spans in self._shard_spans.items()},
            "protected": {
                "count": int(self.protected_size),
                "seen": {f"{k[0]}:{k[1]}": int(s["seen"])
                         for k, s in sorted(self._strata.items())},
            },
        }
        tmp = rdir / "manifest.json.tmp"
        tmp.write_text(json.dumps(payload, sort_keys=True), encoding="ascii")
        os.replace(tmp, rdir / "manifest.json")

    def load(self, out_dir=None) -> bool:
        """Restore the FLUSHED state exactly: rings rebuilt from the
        newest shards (<= capacity rows per env), cursors from the
        manifest, reservoir from protected.npz. Returns False when there
        is no manifest to load."""

        rdir = self._replay_dir(out_dir)
        manifest = rdir / "manifest.json"
        if not manifest.exists():
            return False
        meta = json.loads(manifest.read_text(encoding="ascii"))
        schema = int(meta.get("schema", -1))
        if schema not in _READABLE_SCHEMAS:
            raise ValueError(f"manifest schema={schema} is not supported")
        for key, want in (("n_envs", self.n_envs),
                          ("capacity_per_env", self.capacity_per_env),
                          ("obs_size", self.obs_size),
                          ("vec_dim", self.vec_dim),
                          ("protected_window", self.protected_window)):
            if int(meta[key]) != want:
                raise ValueError(f"manifest {key}={meta[key]} != {want}")
        cursors = [int(v) for v in meta["cursors"]]
        shards = [int(v) for v in meta["totals"]["shards"]]

        C = self.capacity_per_env
        for name in _ROW_FIELDS:
            getattr(self, name)[:] = 0
        for e in range(self.n_envs):
            hi = cursors[e]
            filled = min(hi, C)
            lo = hi - filled
            covered = np.zeros(filled, dtype=bool)
            need = filled
            for n in reversed(range(shards[e])):
                if need == 0:
                    break
                path = rdir / f"env{e}-{n:06d}.npz"
                if not path.exists():
                    continue
                with np.load(path) as z:
                    start = int(z["start"])
                    count = int(z["reward"].shape[0])
                    o_lo, o_hi = max(start, lo), min(start + count, hi)
                    if o_hi <= o_lo:
                        continue
                    fresh = ~covered[o_lo - lo:o_hi - lo]
                    if not fresh.any():
                        continue
                    abs_idx = np.arange(o_lo, o_hi)[fresh]
                    slots = abs_idx % C
                    src = abs_idx - start
                    for name in _ROW_FIELDS:
                        getattr(self, name)[e, slots] = z[name][src]
                    covered[o_lo - lo:o_hi - lo][fresh] = True
                    need -= int(fresh.sum())
            self._total[e] = hi
            self._flushed[e] = hi
            self._shards[e] = shards[e]
        self._shard_spans = {e: [] for e in range(self.n_envs)}
        for key, spans in (meta.get("shard_spans") or {}).items():
            self._shard_spans[int(key)] = [
                [int(a), int(b), int(c)] for a, b, c in spans]
        self._load_protected(rdir, meta.get("protected") or {})
        return True

    def _load_protected(self, rdir: Path, pmeta: dict) -> None:
        self._strata = {}
        seen_map: dict[tuple[int, int], int] = {}
        for key_s, seen in (pmeta.get("seen") or {}).items():
            kind_s, level_s = key_s.split(":")
            seen_map[(int(kind_s), int(level_s))] = int(seen)
        pfile = rdir / "protected.npz"
        if pfile.exists():
            with np.load(pfile) as z:
                for i in range(int(z["env"].shape[0])):
                    window = {name: np.array(z[name][i])
                              for name in _ROW_FIELDS}
                    window["env"] = int(z["env"][i])
                    window["kind"] = int(z["kind"][i])
                    window["level"] = int(z["level"][i])
                    window["event_index"] = int(z["event_index"][i])
                    key = (window["kind"], window["level"])
                    stratum = self._strata.setdefault(
                        key, {"seen": 0, "windows": []})
                    stratum["windows"].append(window)
        for key, stratum in self._strata.items():
            stratum["seen"] = max(seen_map.get(key, 0),
                                  len(stratum["windows"]))
        for key, seen in seen_map.items():
            if key not in self._strata:
                self._strata[key] = {"seen": seen, "windows": []}

    # ------------------------------------------------------------------
    # checkpoint counters
    # ------------------------------------------------------------------
    def iter_rows(self):
        """Chronological (env, slot, row) over the CURRENT ring contents.

        The HindsightRelabeler's mirror is derived state: the trainer
        rebuilds it from these rows after a resume instead of shipping
        the same arrays twice in every checkpoint.
        """

        C = self.capacity_per_env
        for env in range(self.n_envs):
            total = self._total[env]
            for abs_i in range(total - min(total, C), total):
                slot = abs_i % C
                yield env, slot, {
                    "pixels": self.pixels[env, slot],
                    "scene": self.scene[env, slot],
                    "goal_ref": int(self.goal_ref[env, slot]),
                    "base": float(self.base[env, slot]),
                    "terminated": bool(self.terminated[env, slot]),
                    "source": int(self.source[env, slot]),
                }

    def state(self) -> dict:
        """Small JSON-safe dict of counters (arrays travel via flush)."""

        return {
            "schema": _SCHEMA,
            "total_added": [int(v) for v in self._total],
            "flushed": [int(v) for v in self._flushed],
            "shards": [int(v) for v in self._shards],
            "protected_seen": {f"{k[0]}:{k[1]}": int(s["seen"])
                               for k, s in sorted(self._strata.items())},
            "rng_state": self._rng.bit_generator.state,
        }

    def restore(self, state: dict) -> None:
        """Restore counters after load(); keeps reservoir fairness and
        cursor arithmetic identical across a checkpoint boundary."""

        if int(state.get("schema", -1)) not in _READABLE_SCHEMAS:
            raise ValueError(f"replay state schema {state.get('schema')!r}")
        self._total = [int(v) for v in state["total_added"]]
        self._flushed = [int(v) for v in state["flushed"]]
        self._shards = [int(v) for v in state["shards"]]
        for key_s, seen in (state.get("protected_seen") or {}).items():
            kind_s, level_s = key_s.split(":")
            key = (int(kind_s), int(level_s))
            stratum = self._strata.setdefault(key, {"seen": 0, "windows": []})
            stratum["seen"] = max(int(seen), len(stratum["windows"]))
        if "rng_state" in state:
            self._rng.bit_generator.state = state["rng_state"]

    # ------------------------------------------------------------------
    @property
    def size(self) -> int:
        C = self.capacity_per_env
        return int(sum(min(t, C) for t in self._total))

    @property
    def total_added(self) -> int:
        return int(sum(self._total))


__all__ = ["EVENT_COUNTER", "EVENT_DEATH", "EVENT_KINDS", "EVENT_SCENE",
           "SequenceReplay"]
