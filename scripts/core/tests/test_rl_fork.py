"""GOLDEN — rl.fork: the controlled experiment is actually controlled.

WHY A FORK AND NOT A LOGGED NEAR-MISS. In two copies of a game whose
stick-left and stick-right controller codes are swapped, a reasoner's
pixels, prompt and hidden states are identical and the correct action is
different -- so no quantity computed from a frame can ground an action,
and this repo's record is four separate attempts to get one out of a
frame anyway. Only action-conditioned interaction data can. This module
produces it, and the whole value of the data rests on the branches really
being siblings.

What this suite proves, and what each test would catch:

  1. EVERY BRANCH STARTS FROM THE SAME STATE AND EXECUTES ITS CHUNK
     EXACTLY. Proved in one assertion, against a toy world whose end
     state is a closed-form function of (start, chunk): if the restore
     leaked, or the recorded chunk were not the one played, the
     prediction fails. A sibling set that is not really matched turns
     every judgement into noise about where the agent happened to be,
     which is exactly the pose-domination failure findings.md already
     records for per-frame scoring.
  2. THE MASKED HEADS STAY MASKED IN PERTURBATIONS. Measured 2026-08-12:
     a random action stream leaves a course through the pause menu in
     52-398 decisions, and the pause menu is the cheapest scene change in
     the game. An unmasked perturbation branch spends two minutes of a
     reasoner's thinking comparing menu screens.
  3. PERTURBATIONS ARE TEMPORALLY COHERENT. A fresh draw per decision
     makes a body vibrate in place, which is not a continuation of
     anything and cannot be judged.
  4. A GRAFT DIFFERS FROM ITS BASE ON A CONTIGUOUS STRETCH AND NOWHERE
     ELSE -- the nearest counterfactual, and the pair a policy gradient
     can most use.
  5. DEATH IS RECORDED OVER THE WHOLE BRANCH, not just at its last
     frame. A branch that fell, died and respawned is alive at the end,
     and the strongest calibration family rests on that bit.
  6. THE STORE ROUND-TRIPS BY INDEX. Pixels and telemetry rows are read
     by different processes at different rates; if they can drift out of
     alignment, every label points at the wrong pair.
  7. THE MODULE NAMES NO GAME.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from rl.actions import N64_ACTION_SPEC as SPEC  # noqa: E402
from rl.adapter import GameState  # noqa: E402
from rl.config import Config  # noqa: E402
from rl.fork import (  # noqa: E402
    BabblePolicy, ChunkSampler, ForkHarvester, ForkReader, ForkSettings,
    ForkStore)

#: The head the sm64 adapter declares off-limits to a POLICY. Named by
#: index here so the assertions do not depend on the tuple's order.
MASK = {"Start": 0}
MASKED = SPEC.head_names.index("Start")
STICK = SPEC.head_names.index("stick")
NEUTRAL_STICK = 12          # the toy world's zero-motion stick value


# --------------------------------------------------------------- the toy


class _Result:
    def __init__(self, instance_id, pixels, generation=0):
        self.instance_id = instance_id
        self.pixels = pixels
        self.loss_mask = 1.0
        self.restarted = False
        self.generation = generation


class _ToyPool:
    """A world whose end state is a closed form of (start, chunk).

    x advances by (stick - NEUTRAL_STICK) per decision and by nothing
    else, so end = start + sum(stick_t - NEUTRAL_STICK). A leaked restore, a mis-recorded
    chunk, or a branch that quietly started from its predecessor's end
    all break that identity.
    """

    def __init__(self, size: int, tap) -> None:
        self.size = size
        self.tap = tap
        self.x = [1000.0 * (i + 1) for i in range(size)]
        self.dead_until = [0] * size
        self.tick = 0

    def start(self):
        return self

    def close(self):
        return None

    def step(self, controls):
        self.tick += 1
        results = []
        for index, control in enumerate(controls):
            stick = int(getattr(control, "stick_x", 0))
            self.x[index] += float(stick - NEUTRAL_STICK)
            alive = self.tick >= self.dead_until[index]
            self.tap(index, None, SimpleNamespace(
                native_frame_idx=self.tick, level_id=1, area_id=1,
                star_count=0, mario_x=self.x[index], mario_y=0.0, mario_z=0.0,
                is_paused=False, is_death_anim=not alive, game_complete=False))
            results.append(_Result(index, np.full((24, 32, 3), index + 1,
                                                  dtype=np.uint8)))
        return results

    def capture_slot(self, index):
        return repr(self.x[index]).encode()

    def restore_slot(self, index, payload):
        self.x[index] = float(payload.decode())


class _ToyAdapter:
    name = "toy"
    counter_names = ("c",)
    channel_names = ("x", "y", "z")
    policy_action_mask = MASK

    def read(self, sample) -> GameState:
        if not sample.valid:
            return GameState.invalid()
        return GameState(valid=True, position=(sample.x, sample.y, sample.z),
                         counters=(sample.star_count,), scene=(1, 1),
                         alive=not sample.is_death_anim, frozen=False,
                         in_world=True)

    def new_reset_script(self, config):
        return _DoneScript()


class _DoneScript:
    seed = 0
    done = True
    failed = False
    ticks = 0

    def reset(self):
        return None

    def act(self, state):
        from sm64rl.env.actions import FactoredAction

        return FactoredAction(stick_index=NEUTRAL_STICK, a=False, b=False, z=False,
                              start=False, c_index=0)


class _ToyControl:
    """Enough of a ControllerState for the toy world to read a stick."""

    def __init__(self, stick_x):
        self.stick_x = stick_x


def _harvester(tmp: Path, settings: ForkSettings, seed: int = 0):
    config = Config(n_envs=2, obs_size=16, game="sm64")
    adapter = _ToyAdapter()
    policy = BabblePolicy(SPEC, np.random.default_rng(seed))
    harvester = ForkHarvester(
        config, adapter, tmp, settings, policy, n_envs=2, seed=seed,
        pool_factory=lambda: _ToyPool(2, harvester_ref[0]._tap),
        telemetry_parser=lambda payload: payload)
    harvester_ref = [harvester]
    harvester.spec = SPEC
    harvester.sampler = ChunkSampler(SPEC, np.random.default_rng(seed),
                                     mask=MASK)
    return harvester


def _patch_controls(monkey: dict):
    """Route FactoredAction -> the toy control the pool understands."""

    import rl.fork as fork_module

    original = fork_module.ControllerState
    monkey["original"] = original

    class _Shim:
        @staticmethod
        def from_factored_action(row):
            return _ToyControl(int(row["stick"]))

    fork_module.ControllerState = _Shim
    return original


def _unpatch(monkey: dict):
    import rl.fork as fork_module

    fork_module.ControllerState = monkey["original"]


# ---------------------------------------------------------------- tests


def test_every_branch_starts_from_the_same_state_and_plays_its_chunk():
    monkey: dict = {}
    _patch_controls(monkey)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            settings = ForkSettings(horizon=6, branches=4, policy_branches=2,
                                    prefix_min=5, prefix_max=5,
                                    context_frames=2, clip_frames=2,
                                    obs_size=16)
            harvester = _harvester(Path(tmp), settings, seed=3)
            with harvester:
                harvester.anchor_all(max_steps=4)
                records = harvester.round(0)
            assert records, "the round produced no forks"
            for record, pixels in records:
                start = record.fork_position[0]
                assert len(record.branches) == 4, record.meta()
                for branch in record.branches:
                    chunk = np.asarray(branch.chunk, dtype=np.int64)
                    predicted = start + float((chunk[:, STICK] - NEUTRAL_STICK).sum())
                    assert abs(branch.end_position[0] - predicted) < 1e-6, (
                        f"branch {branch.key} ended at "
                        f"{branch.end_position[0]} but its recorded chunk "
                        f"predicts {predicted} from the shared fork state "
                        f"{start}: either the restore leaked or the chunk "
                        f"recorded is not the chunk played")
                assert len(pixels["clips"]) == 4
                assert len(pixels["context"]) >= 1
    finally:
        _unpatch(monkey)


def test_two_identical_chunks_land_in_the_same_place():
    """The sibling property, stated the way a reader would check it."""

    monkey: dict = {}
    _patch_controls(monkey)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            settings = ForkSettings(horizon=4, branches=2, policy_branches=0,
                                    prefix_min=3, prefix_max=3,
                                    context_frames=1, clip_frames=1,
                                    obs_size=16)
            harvester = _harvester(Path(tmp), settings, seed=5)
            fixed = np.zeros((4, SPEC.n_heads), dtype=np.int64)
            fixed[:, STICK] = 20
            harvester.sampler.perturbations = (
                lambda base, horizon, count, offset=0: [
                    ("hold", fixed.copy())])
            with harvester:
                harvester.anchor_all(max_steps=4)
                records = harvester.round(0)
            for record, _pixels in records:
                ends = {b.end_position[0] for b in record.branches}
                assert len(ends) == 1, (
                    f"two branches playing the SAME chunk from one savestate "
                    f"ended in different places {ends}: they are not siblings")
    finally:
        _unpatch(monkey)


def test_the_masked_head_is_pinned_in_every_perturbation():
    sampler = ChunkSampler(SPEC, np.random.default_rng(0), mask=MASK)
    base = np.zeros((12, SPEC.n_heads), dtype=np.int64)
    for kind, chunk in sampler.perturbations(base, 12, 6):
        assert chunk.shape == (12, SPEC.n_heads), (kind, chunk.shape)
        assert (chunk[:, MASKED] == 0).all(), (
            f"a {kind} perturbation varied a head the adapter says a policy "
            f"may not vary; a random stream reaches the pause menu in "
            f"52-398 decisions")
    # With no mask declared the head is free again -- the mechanism is
    # generic and the declaration is the game's (rule 7).
    free = ChunkSampler(SPEC, np.random.default_rng(0), mask={})
    seen = set()
    for _kind, chunk in free.perturbations(base, 12, 12):
        seen.update(int(v) for v in chunk[:, MASKED])
    assert len(seen) > 1, seen


def test_the_kinds_rotate_so_a_harvest_is_not_all_grafts():
    """The defect the first live smoke found: 528 grafts and 0 holds.

    The fork loop asks for ONE perturbation per branch, so without an
    offset every branch got kind index 0. A graft is a near-copy of the
    policy's own chunk, so a sibling set made only of grafts has almost
    no behavioural contrast -- and a two-minute judge call spent on two
    near-copies buys the answer "tie".
    """

    sampler = ChunkSampler(SPEC, np.random.default_rng(0), mask=MASK)
    base = np.zeros((12, SPEC.n_heads), dtype=np.int64)
    kinds = [sampler.perturbations(base, 12, 1, offset=k)[0][0]
             for k in range(6)]
    assert len(set(kinds)) == 3, kinds
    assert kinds[:3] == kinds[3:], f"the rotation must be stable: {kinds}"


def test_perturbations_are_temporally_coherent():
    sampler = ChunkSampler(SPEC, np.random.default_rng(1), mask=MASK)
    held = sampler.held(20, segments=1)
    assert len({tuple(row) for row in held}) == 1, (
        "a held chunk is ONE action for the whole horizon")
    two = sampler.held(20, segments=2)
    assert 1 <= len({tuple(row) for row in two}) <= 2, two


def test_a_graft_differs_on_one_contiguous_stretch():
    sampler = ChunkSampler(SPEC, np.random.default_rng(2), mask=MASK)
    base = np.zeros((18, SPEC.n_heads), dtype=np.int64)
    base[:, STICK] = 1
    for _ in range(12):
        grafted = sampler.graft(base, 18)
        differs = np.flatnonzero((grafted != base).any(axis=1))
        if differs.size == 0:
            continue        # the uniform draw happened to match the base
        span = differs.max() - differs.min() + 1
        assert span == differs.size, (
            f"a graft must replace ONE contiguous window, changed rows "
            f"{differs.tolist()}")


def test_a_branch_that_died_and_respawned_is_not_recorded_as_alive():
    monkey: dict = {}
    _patch_controls(monkey)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            settings = ForkSettings(horizon=6, branches=2, policy_branches=0,
                                    prefix_min=3, prefix_max=3,
                                    context_frames=1, clip_frames=1,
                                    obs_size=16)
            harvester = _harvester(Path(tmp), settings, seed=11)
            with harvester:
                harvester.anchor_all(max_steps=4)
                # Kill instance 0 for the middle of every branch, so it is
                # ALIVE again by the branch's last frame.
                pool = harvester.pool
                original_step = pool.step

                def step(controls):
                    pool.dead_until[0] = pool.tick + 2
                    return original_step(controls)

                pool.step = step
                records = harvester.round(0)
            for record, _pixels in records:
                if record.instance != 0:
                    continue
                for branch in record.branches:
                    assert not branch.alive, (
                        "a branch that died mid-chunk must not be recorded "
                        "as alive because it recovered by the last frame; "
                        "the death family is the kill condition's evidence")
    finally:
        _unpatch(monkey)


def test_the_store_round_trips_by_index():
    with tempfile.TemporaryDirectory() as tmp:
        from rl.fork import ForkRecord

        settings = ForkSettings(horizon=4, branches=2, clip_frames=2,
                                context_frames=2, obs_size=16)
        store = ForkStore(Path(tmp), settings, shard_size=2)
        for i in range(5):
            record = ForkRecord(
                fork_id=f"f{i}", index=-1, instance=0, round=i, horizon=4,
                prefix=3, ring_id="anchor", fork_position=[float(i)],
                fork_scene=[1, 1], fork_counters=[0])
            store.add(record, {
                "context": [np.full((24, 32, 3), i + 1, dtype=np.uint8)] * 2,
                "clips": [[np.full((24, 32, 3), 10 * i + b + 1,
                                   dtype=np.uint8)] * 2 for b in range(2)]})
        store.close()

        reader = ForkReader(Path(tmp))
        assert len(reader) == 5
        for i in range(5):
            assert reader.records[i]["index"] == i
            assert reader.records[i]["fork_id"] == f"f{i}"
            pixels = reader.pixels(i)
            assert len(pixels["clips"]) == 2
            assert int(pixels["clips"][0][0][0, 0, 0]) == 10 * i + 1, (
                "clip pixels must belong to the record at the same index; if "
                "these can drift, every label points at the wrong pair")
            assert pixels["context_obs"].shape[1] == 16


def test_the_module_names_no_game():
    import re

    banned = re.compile(
        r"\b(mario|luigi|bowser|castle|painting|bob[- ]?omb|nintendo|"
        r"coin|goomba|koopa|stars?)\b", re.IGNORECASE)
    source = (REPO / "scripts" / "core" / "rl" / "fork.py").read_text(
        encoding="utf-8")
    hits = banned.findall(source)
    assert not hits, f"rl/fork.py names a game: {hits}"
    assert "rl.games" not in source


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_fork")
