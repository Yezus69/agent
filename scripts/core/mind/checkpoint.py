"""Complete continual-learning state, saved and restored EXACTLY.

The audit's finding: the previous line saved model weights and threw away
optimizer state, RNG, counters, curriculum and most experience, so every
resume forgot its lifetime and spent hours becoming ready again. Here a
checkpoint is the WHOLE agent: models, optimizers, return-normalizer
buffers, every RNG, every counter, the novelty/scene counts, the place
graph, the goal bank, the savestate ring, the director's ledger, the
boot anchors, and a pointer to the replay shards (which persist
continuously beside it). Loading one must reproduce the next train step
bit-for-bit on the same data — the golden e2e test asserts it.

Layout under <out>/ckpt/<tag>/ with <out>/ckpt/LATEST naming the tag
(a text pointer, because os.replace cannot swap non-empty directories on
Windows). Old checkpoints are pruned to cfg.checkpoint_keep.
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch


def _mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def _torch_rng_state() -> dict:
    return {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (torch.cuda.get_rng_state_all()
                       if torch.cuda.is_available() else []),
        "torch_mps": (torch.mps.get_rng_state()
                      if _mps_available() else None),
    }


def _restore_torch_rng_state(state: dict, log=print) -> None:
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda"):
        try:
            torch.cuda.set_rng_state_all(state["torch_cuda"])
        except RuntimeError:
            log("checkpoint: cuda rng not restored (device count changed)")
    mps_state = state.get("torch_mps")
    if _mps_available() and mps_state is not None:
        try:
            torch.mps.set_rng_state(mps_state)
        except RuntimeError:
            log("checkpoint: mps rng not restored (backend changed)")


def _write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True),
                   encoding="ascii")
    tmp.replace(path)


def _scene_key(scene) -> str:
    return ",".join(str(int(v)) for v in scene)


def _novelty_state(novelty) -> dict:
    """rl.reward.NoveltyCounts -> json-able (keys are ((scene), i, j, k))."""

    rows = []
    for key, count in novelty.counts.items():
        scene, rest = key[0], key[1:]
        rows.append([_scene_key(scene), [int(v) for v in rest], int(count)])
    return {"cell": novelty.cell, "rows": rows}


def _restore_novelty(novelty, state: dict) -> None:
    novelty.counts.clear()
    for scene_key, rest, count in state["rows"]:
        scene = tuple(int(v) for v in scene_key.split(",")) if scene_key else ()
        novelty.counts[(scene,) + tuple(rest)] = int(count)


def _minters_state(goal_minter, ring_minter) -> dict:
    """THE TWO EXPLORATION RATCHETS (2026-08-21).

    Both minters carry the only record of WHERE THE AGENT HAS ALREADY
    LOOKED -- the ring minter's seen-cells and per-target closest
    approaches, the goal minter's visit counts and approach records --
    and neither was in the checkpoint. A resumed lineage therefore
    restored its map and its bank and then re-minted places it already
    knew, which is not continual learning; it is a fresh run wearing an
    old coat.
    """

    def _cells(counts) -> list:
        return [[_scene_key(key[0]), [int(v) for v in key[1:]], int(value)]
                for key, value in counts.items()]

    out = {"schema": 1}
    if ring_minter is not None:
        out["ring"] = {
            "seen": [[_scene_key(k[0]), [int(v) for v in k[1:]]]
                     for k in ring_minter.seen],
            "scenes": [_scene_key(s) for s in ring_minter.scenes],
            "best_approach": {str(k): float(v)
                              for k, v in ring_minter.best_approach.items()},
            "minted_approach": {
                str(k): float(v)
                for k, v in ring_minter.minted_approach.items()},
            "last_mint_tick": int(ring_minter.last_mint_tick),
            "last_approach_tick": int(ring_minter.last_approach_tick),
        }
    if goal_minter is not None:
        out["goal"] = {
            "visits": _cells(goal_minter.visits),
            "best": {str(k): float(v) for k, v in goal_minter.best.items()},
            "considered": int(goal_minter.considered),
            "minted": int(goal_minter.minted),
            "by_source": {str(k): int(v)
                          for k, v in goal_minter.by_source.items()},
        }
    return out


def _restore_minters(goal_minter, ring_minter, state: dict) -> None:
    def _key(scene_key, rest) -> tuple:
        scene = tuple(int(v) for v in scene_key.split(",")) if scene_key \
            else ()
        return (scene,) + tuple(int(v) for v in rest)

    ring = state.get("ring") or {}
    if ring_minter is not None and ring:
        ring_minter.seen = {_key(s, rest) for s, rest in ring.get("seen", [])}
        ring_minter.scenes = {
            tuple(int(v) for v in s.split(",")) if s else ()
            for s in ring.get("scenes", [])}
        ring_minter.best_approach = {
            str(k): float(v) for k, v in (ring.get("best_approach") or {}).items()}
        ring_minter.minted_approach = {
            str(k): float(v)
            for k, v in (ring.get("minted_approach") or {}).items()}
        ring_minter.last_mint_tick = int(ring.get("last_mint_tick", -10 ** 9))
        ring_minter.last_approach_tick = int(
            ring.get("last_approach_tick", -10 ** 9))
    goal = state.get("goal") or {}
    if goal_minter is not None and goal:
        goal_minter.visits = {_key(s, rest): int(c)
                              for s, rest, c in goal.get("visits", [])}
        goal_minter.best = {str(k): float(v)
                            for k, v in (goal.get("best") or {}).items()}
        goal_minter.considered = int(goal.get("considered", 0))
        goal_minter.minted = int(goal.get("minted", 0))
        goal_minter.by_source = {str(k): int(v)
                                 for k, v in (goal.get("by_source") or {}).items()}


def _scenes_state(scenes) -> dict:
    return scenes.meta()


def _restore_scenes(scenes, state: dict) -> None:
    scenes.counts.clear()
    scenes.order.clear()
    for scene in state.get("order", []):
        scenes.order.append(tuple(int(v) for v in scene))
    for row in state.get("counts", []):
        scenes.counts[tuple(int(v) for v in row["scene"])] = int(row["count"])


def save_checkpoint(out: Path, tag: str, *, cfg, wm, ac, opt_wm, opt_actor,
                    opt_critic, graph, bank, ring, director, replay,
                    novelty, scenes, rng: np.random.Generator,
                    counters: dict, boot_anchors: dict[int, bytes],
                    goal_minter=None, ring_minter=None,
                    native_identity: dict | None = None,
                    keep: int = 3, log=print,
                    extra_files: dict | None = None) -> Path:
    root = Path(out) / "ckpt"
    target = root / tag
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)

    torch.save({
        "wm": wm.state_dict(),
        "ac": ac.state_dict(),
        "opt_wm": opt_wm.state_dict(),
        "opt_actor": opt_actor.state_dict(),
        "opt_critic": opt_critic.state_dict(),
    }, target / "models.pt")
    torch.save({
        **_torch_rng_state(),
        "numpy": rng.bit_generator.state,
        "python": random.getstate(),
    }, target / "rng.pt")

    graph.save(target / "graph")
    bank.save(target / "goals")
    ring.save(target / "ring")
    director.save(target / "director")
    replay.flush()

    anchors = target / "anchors"
    anchors.mkdir(exist_ok=True)
    for env, payload in boot_anchors.items():
        (anchors / f"boot-{int(env):02d}.state").write_bytes(payload)

    _write_json(target / "state.json", {
        "schema": int(getattr(cfg, "mind_schema", 1)),
        "config": cfg.to_dict(),
        "counters": counters,
        "novelty": _novelty_state(novelty),
        "scenes": _scenes_state(scenes),
        "minters": _minters_state(goal_minter, ring_minter),
        "native_identity": native_identity,
        "replay_state": replay.state(),
    })
    # extra files land BEFORE the LATEST pointer flips: a checkpoint
    # must never be findable while still missing a part (review finding
    # — a crash in the gap orphaned mission.json and re-paid milestones)
    for name, payload in (extra_files or {}).items():
        _write_json(target / name, payload)
    (root / "LATEST.tmp").write_text(tag, encoding="ascii")
    (root / "LATEST.tmp").replace(root / "LATEST")

    # The FIRST checkpoint of a run is the entitlement curve's zero
    # point; rotation never eats it (run1's early points were pruned and
    # the baseline had to be rebuilt by hand — once was enough).
    kept = sorted((d for d in root.iterdir()
                   if d.is_dir() and not d.name.startswith("first-")),
                  key=lambda d: d.stat().st_mtime)
    for stale in kept[:-max(1, int(keep))]:
        shutil.rmtree(stale, ignore_errors=True)
    log(f"checkpoint: {tag} saved")
    return target


def latest_checkpoint(out: Path) -> Path | None:
    root = Path(out) / "ckpt"
    pointer = root / "LATEST"
    if not pointer.exists():
        return None
    target = root / pointer.read_text(encoding="ascii").strip()
    return target if target.exists() else None


def load_checkpoint(target: Path, *, wm, ac, opt_wm, opt_actor, opt_critic,
                    graph, bank_loader, ring_loader, director, replay,
                    novelty, scenes, rng: np.random.Generator,
                    device, goal_minter=None, ring_minter=None,
                    replay_dir=None, log=print) -> dict:
    """Restore everything in place; returns {counters, boot_anchors, ...}.

    `bank_loader(dir) -> GoalBank|None` and `ring_loader(dir) ->
    SavestateRing|None` are injected because those classes own their own
    load classmethods with capacity arguments the caller holds.
    """

    target = Path(target)
    blob = torch.load(target / "models.pt", map_location=device,
                      weights_only=False)
    wm.load_state_dict(blob["wm"])
    ac.load_state_dict(blob["ac"])
    opt_wm.load_state_dict(blob["opt_wm"])
    opt_actor.load_state_dict(blob["opt_actor"])
    opt_critic.load_state_dict(blob["opt_critic"])

    rng_blob = torch.load(target / "rng.pt", map_location="cpu",
                          weights_only=False)
    _restore_torch_rng_state(rng_blob, log=log)
    rng.bit_generator.state = rng_blob["numpy"]
    random.setstate(rng_blob["python"])

    state = json.loads((target / "state.json").read_text(encoding="ascii"))
    _restore_novelty(novelty, state["novelty"])
    _restore_scenes(scenes, state["scenes"])
    _restore_minters(goal_minter, ring_minter, state.get("minters") or {})
    graph.load(target / "graph")
    bank = bank_loader(target / "goals")
    ring = ring_loader(target / "ring")
    director.load(target / "director")
    if replay.out_dir is not None:      # eval stacks carry no replay
        replay.load(replay_dir)
        replay.restore(state.get("replay_state", {}))

    boot_anchors: dict[int, bytes] = {}
    anchors = target / "anchors"
    if anchors.exists():
        for path in sorted(anchors.glob("boot-*.state")):
            boot_anchors[int(path.stem.split("-")[1])] = path.read_bytes()
    log(f"checkpoint: {target.name} loaded "
        f"(schema {state.get('schema')}, counters {state.get('counters')})")
    return {"counters": state.get("counters", {}), "bank": bank,
            "ring": ring, "boot_anchors": boot_anchors,
            "config": state.get("config", {}),
            "native_identity": state.get("native_identity")}


__all__ = ["latest_checkpoint", "load_checkpoint", "save_checkpoint"]
