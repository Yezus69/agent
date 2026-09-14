import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from couch.learn.anchors import host_copy
from couch.memory.replay import LEDGER_KIND
from couch.runtime.publish import replace
from couch.teacher.guards import FAMILY, SOURCE


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def write(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value))
    replace(tmp, path)


def performance(replay, ledger, start, end, elapsed_s, w_im):
    goals = replay.goals
    ids = replay.m["goal_instance_id"][max(0, start) : end]
    ids = ids[(ids > 0) & (ids < len(goals))]
    counts = np.bincount(goals["type"][ids[goals["valid"][ids].astype(bool)]], minlength=8)
    types = sorted(np.flatnonzero(counts)[np.argsort(-counts[counts > 0], kind="stable")[:2]].tolist())
    value = resets = 0
    for r in ledger:
        if r["t"] >= end:
            continue
        kind = LEDGER_KIND[int(r["kind"])]
        resets += kind == "reset"
        if r["t"] < start or r["soft"]:
            continue
        if kind == "root_event":
            value += 5
        elif kind == "completion" and 0 < r["instance"] < len(goals):
            g = goals[int(r["instance"])]
            value += (
                g["valid"]
                and g["family"] != FAMILY.index("place")
                and g["source"] in (SOURCE.index("teacher"), SOURCE.index("self"))
            )
    return dict(
        rate=float(value * 900 / max(elapsed_s, 900)),
        types=types,
        resets=int(resets),
        w_im=float(w_im),
        complete=elapsed_s >= 900,
    )


class Rollback:
    def __init__(self, run, cfg):
        self.root, self.cfg = Path(run) / "checkpoints", cfg["runtime"]["rollback"]
        self.root.mkdir(exist_ok=True)
        self.previous = read(self.root / "rate.json")

    def observe(self, now, value):
        prev, c = self.previous, self.cfg
        if not value.get("complete") or (prev is not None and now - prev["time"] < c["window_min"] * 60):
            return None
        self.previous = dict(value, time=now)
        write(self.root / "rate.json", self.previous)
        if (
            prev is None
            or prev["rate"] < c["min_rate_prev"]
            or value["rate"] >= c["drop_frac"] * prev["rate"]
            or any(value[k] != prev[k] for k in ("types", "resets", "w_im"))
        ):
            return None
        snapshots = [
            s
            for s in read(self.root / "snapshots.json", [])
            if s.get("eligible")
            and now - c["keep_min"] * 60 <= s["time"] <= now
            and all(s[k] == value[k] for k in ("types", "resets", "w_im"))
            and (self.root / s["file"]).exists()
        ]
        if not snapshots:
            return None
        best = max(snapshots, key=lambda s: (s["rate"], s["time"]))
        request = dict(best, requested_at=now, freeze_until=now + c["freeze_min"] * 60)
        write(self.root / "rollback.json", request)
        return request


class Checkpoints:
    def __init__(self, run, cfg, now=None):
        self.root, self.cfg = Path(run) / "checkpoints", cfg["runtime"]
        self.root.mkdir(exist_ok=True)
        self.pool, self.pending = ThreadPoolExecutor(1), None
        self.saved = self.marked = time.time() if now is None else now
        self.applied = read(self.root / "rollback_applied.json", {})
        self.freeze_until = self.applied.get("freeze_until", 0)
        self.republish = self.saved < self.freeze_until

    def restore(self, trainer, meta=None):
        if meta is None:
            snapshots = read(self.root / "snapshots.json", [])
            meta = read(self.root / "checkpoint.json", snapshots[-1] if snapshots else None)
            if self.applied and (self.republish or meta is None or meta["time"] < self.applied["requested_at"]):
                meta = self.applied
        if meta is None:
            return None
        if Path(meta["file"]).name != meta["file"]:
            raise ValueError("Checkpoint must be inside the run checkpoint directory")
        saved = torch.load(self.root / meta["file"], map_location="cpu", weights_only=False)
        trainer.load_state_dict(saved["state"])
        approved = saved.get("approved", saved)
        trainer.approved.state, trainer.approved.sidecar, trainer.approved.blob = (
            approved["state"],
            approved["sidecar"],
            approved["blob"],
        )
        trainer.approved.blocked = approved.get("blocked", False)
        trainer.batch = None
        trainer.counters.update(saved["counters"])
        self.saved, self.marked = meta["time"], meta["time"]
        return meta

    def update(self, trainer, now, tick):
        if self.pending is not None and self.pending.done():
            self.pending.result()
            self.pending = None
        request = read(self.root / "rollback.json", {})
        rolled = None
        if request and (self.republish or request.get("requested_at") != self.applied.get("requested_at")):
            self.restore(trainer, request)
            self.applied, self.freeze_until = request, request["freeze_until"]
            self.republish = False
            write(self.root / "rollback_applied.json", request)
            rolled = trainer.approved.publish()
        approved = trainer.approved
        if (
            self.pending is None
            and approved.blob is not None
            and now - self.saved >= self.cfg["rollback"]["snapshot_every_min"] * 60
        ):
            stats = read(self.root.parent / "actor_stats.json", {}).get("rollback", {})
            meta = dict(rate=0, types=[], resets=0) | stats
            meta.update(time=now, tick=int(tick), step=int(approved.sidecar["step"]), w_im=approved.sidecar["w_im"])
            meta["eligible"] = bool(
                self.publish_allowed(now) and stats.get("complete") and stats.get("w_im") == meta["w_im"]
            )
            meta["file"] = f"snapshot-{int(now * 1000)}-{meta['step']}.pt"
            mark = now - self.marked >= self.cfg["checkpoint_interval_s"]
            payload = dict(
                state=approved.state,
                sidecar=approved.sidecar,
                blob=approved.blob,
                counters=copy.deepcopy(trainer.counters),
            )
            self.pending = self.pool.submit(self.save, payload, meta, mark)
            self.saved = now
            if mark:
                self.marked = now
        return rolled

    def save(self, payload, meta, mark):
        path = self.root / meta["file"]
        torch.save(payload, path.with_suffix(".tmp"))
        replace(path.with_suffix(".tmp"), path)
        snapshots = read(self.root / "snapshots.json", []) + [meta]
        cutoff = meta["time"] - self.cfg["rollback"]["keep_min"] * 60
        kept = [s for s in snapshots if s["time"] >= cutoff]
        write(self.root / "snapshots.json", kept)
        if mark:
            write(self.root / "checkpoint.json", meta)
        checkpoint = read(self.root / "checkpoint.json", {}).get("file")
        requested = read(self.root / "rollback.json", {}).get("file")
        for s in snapshots:
            if s not in kept and s["file"] not in (checkpoint, requested):
                (self.root / s["file"]).unlink(missing_ok=True)

    def publish_allowed(self, now):
        return now >= self.freeze_until

    def finalize(self, trainer, now, tick):
        if self.pending is not None:
            self.pending.result()
            self.pending = None
        approved = trainer.approved
        state = host_copy(trainer.state_dict())
        meta = dict(
            time=now,
            tick=int(tick),
            step=int(state["step"]),
            approved_step=None if approved.sidecar is None else int(approved.sidecar["step"]),
            eligible=False,
            final=True,
        )
        meta["file"] = f"final-{int(now * 1000)}-{meta['step']}.pt"
        payload = dict(
            state=state,
            sidecar=approved.sidecar,
            blob=approved.blob,
            counters=copy.deepcopy(trainer.counters),
            approved=dict(state=approved.state, sidecar=approved.sidecar, blob=approved.blob, blocked=approved.blocked),
        )
        self.save(payload, meta, True)
        write(self.root / "final.json", meta)
        return meta

    def close(self):
        self.pool.shutdown(wait=True)
        if self.pending is not None:
            self.pending.result()
