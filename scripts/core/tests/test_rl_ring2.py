"""GOLDEN — rl.ring2: the ring boundary is enforced by types, not habit.

The load-bearing check here is the last one: a STATIC scan proving the
learner package never imports telemetry, the game adapter, or the game
modules. Rule 4 (telemetry never enters observations) and rule 7
(game-specific code lives in the adapter) both stop being promises and
become something the golden suite can fail on.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from rl.ring2 import (  # noqa: E402
    RING2_CONSUMERS, PolicyObservation, Ring2Batch, Ring2Error, Ring2Sample,
    require_ring2_consumer)

LEARNER_DIR = REPO / "scripts" / "core" / "rl" / "learner"
# Modules the learner must never reach for. Importing any of them would
# either put telemetry in the policy's path or bolt a game to it.
FORBIDDEN_PREFIXES = (
    "rl.ring2", "rl.adapter", "rl.games", "rl.reward", "rl.rings",
    "rl.vecenv", "rl.director", "rl.claim", "rl.practice",
    "sm64rl", "eye", "hudread", "screenread", "atlas2", "servo2",
    "attempt2", "director", "harness", "telemetry",
)


def test_policy_observation_is_pixels_only() -> None:
    fields = set(PolicyObservation.__dataclass_fields__)
    assert fields == {"pixels"}, fields
    frame = np.zeros((96, 96, 3), dtype=np.uint8)
    observation = PolicyObservation(frame)
    assert observation.pixels.shape == (96, 96, 3)
    for bad in (np.zeros((96, 96, 3), dtype=np.float32),
                np.zeros((96, 96), dtype=np.uint8),
                np.zeros((96, 128, 3), dtype=np.uint8),
                [[0]]):
        try:
            PolicyObservation(bad)
        except (TypeError, ValueError):
            continue
        raise AssertionError(f"accepted a bad observation: {type(bad)}")


def test_consumer_gate() -> None:
    for consumer in RING2_CONSUMERS:
        assert require_ring2_consumer(consumer) == consumer
    for bad in ("policy", "learner", "", None, "Reward_Adapter"):
        try:
            require_ring2_consumer(bad)
        except Ring2Error:
            continue
        raise AssertionError(f"undeclared consumer accepted: {bad!r}")


def test_batch_open_requires_a_declared_consumer() -> None:
    batch = Ring2Batch((Ring2Sample.missing(),))
    assert len(batch) == 1
    assert batch.open("reward_adapter")[0].valid is False
    try:
        batch.open("policy")
    except Ring2Error:
        return
    raise AssertionError("Ring2Batch.open accepted an undeclared consumer")


class _Telem:
    native_frame_idx = 42
    level_id = 16
    area_id = 1
    star_count = 3
    mario_x, mario_y, mario_z = -1328.5, 260.0, 4664.25
    is_paused = False
    is_death_anim = True
    game_complete = False


def test_sample_projection() -> None:
    sample = Ring2Sample.from_telem_v1(_Telem())
    assert sample.valid and sample.level_id == 16 and sample.star_count == 3
    assert sample.position == (-1328.5, 260.0, 4664.25)
    assert sample.is_death_anim is True
    row = sample.as_row()
    assert row["stars"] == 3 and row["death"] is True
    missing = Ring2Sample.missing()
    assert missing.valid is False


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module)
    return names


def test_learner_package_never_imports_telemetry_or_a_game() -> None:
    modules = sorted(LEARNER_DIR.glob("*.py"))
    assert len(modules) >= 3, "learner package unexpectedly empty"
    for path in modules:
        for name in _imports(path):
            for prefix in FORBIDDEN_PREFIXES:
                assert not (name == prefix or name.startswith(prefix + ".")), (
                    f"{path.name} imports {name!r}: the learner must not "
                    f"reach telemetry or a game (v3 rules 4 and 7)")


def _identifiers(path: Path) -> set[str]:
    """Every NAME token in a module -- code only, no prose."""

    import io
    import tokenize

    names: set[str] = set()
    with io.open(path, "rb") as handle:
        for token in tokenize.tokenize(handle.readline):
            if token.type == tokenize.NAME:
                names.add(token.string.lower())
    return names


def test_learner_never_names_a_ring2_field() -> None:
    """No telemetry field can be referenced from learner CODE.

    Docstrings are excluded on purpose -- the learner is allowed to
    explain that it does not touch telemetry; it is not allowed to.
    """

    forbidden = {"ring2", "telemetry", "mario", "level_id", "star_count",
                 "savestate", "adapter"}
    for path in LEARNER_DIR.glob("*.py"):
        overlap = _identifiers(path) & forbidden
        assert not overlap, f"{path.name} references {sorted(overlap)}"


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_ring2")
