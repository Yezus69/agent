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
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (torch.cuda.get_rng_state_all()
                       if torch.cuda.is_available() else []),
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
                    device, log=print) -> dict:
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
    torch.set_rng_state(rng_blob["torch_cpu"])
    if torch.cuda.is_available() and rng_blob["torch_cuda"]:
        try:
            torch.cuda.set_rng_state_all(rng_blob["torch_cuda"])
        except RuntimeError:
            log("checkpoint: cuda rng not restored (device count changed)")
    rng.bit_generator.state = rng_blob["numpy"]
    random.setstate(rng_blob["python"])

    state = json.loads((target / "state.json").read_text(encoding="ascii"))
    _restore_novelty(novelty, state["novelty"])
    _restore_scenes(scenes, state["scenes"])
    graph.load(target / "graph")
    bank = bank_loader(target / "goals")
    ring = ring_loader(target / "ring")
    director.load(target / "director")
    if replay.out_dir is not None:      # eval stacks carry no replay
        replay.load()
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
            "config": state.get("config", {})}


__all__ = ["latest_checkpoint", "load_checkpoint", "save_checkpoint"]
