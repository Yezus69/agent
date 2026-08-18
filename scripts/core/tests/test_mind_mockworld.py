"""GOLDEN -- mind.mockworld: the proof world's physics, telemetry, and
fleet contract. CPU-only, no emulator.

Load-bearing claims: same seed + same actions give identical pixels AND
telemetry (exact, not statistical); a savestate restore is bit-exact
continuation; the hazard emits an is_death_anim rising edge, freezes
position for exactly 8 ticks, then respawns at spawn; the A burst
crosses the strip where walking dies (the world contains a learnable
survival skill); the portal changes scene; the star pays its counter
exactly once and returns on restore; and MockAdapter/TrivialScript
satisfy the rl.adapter protocols so the trainer boots against the mock
unchanged.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from rl.adapter import GameAdapter, ResetScript  # noqa: E402
from rl.ring2 import Ring2Sample  # noqa: E402
from sm64rl.env.actions import FactoredAction  # noqa: E402

from mind.mockworld import (  # noqa: E402
    ENTRY_B, MockAdapter, MockFleet, NEUTRAL, SPAWN_A, STAR_RGB,
    TrivialScript)

OBS = 64
FULL_E = 3      # 1 + direction*3 + magnitude: E=0, full=2
FULL_N = 9      # N=2


def _act(stick: int = 0, a: bool = False) -> FactoredAction:
    return FactoredAction(stick_index=stick, a=a, b=False, z=False,
                          start=False, c_index=0)


def _place(fleet: MockFleet, env: int, **overrides) -> bytes:
    """Craft a state via the pinned pickled-dict savestate format."""

    state = pickle.loads(fleet.capture(env))
    state.update(overrides)
    payload = pickle.dumps(state)
    fleet.restore(env, payload)
    return payload


def _run(fleet: MockFleet, actions):
    frames, samples = [], []
    for action in actions:
        steps = fleet.step([action] * fleet.size)
        frames.append([s.frame for s in steps])
        samples.append([s.sample for s in steps])
        for s in steps:
            assert s.restarted is False
    return frames, samples


def test_determinism() -> None:
    script = ([_act(FULL_E)] * 10 + [_act(FULL_N, a=True)] * 3
              + [_act(FULL_E, a=True)] * 5 + [_act(21)] * 6
              + [_act(0)] * 2 + [_act(FULL_E)] * 14)
    one = MockFleet(2, seed=11, obs_size=OBS)
    two = MockFleet(2, seed=11, obs_size=OBS)
    frames1, samples1 = _run(one, script)
    frames2, samples2 = _run(two, script)
    for t in range(len(script)):
        for e in range(2):
            assert frames1[t][e].shape == (OBS, OBS, 3)
            assert frames1[t][e].dtype == np.uint8
            assert np.array_equal(frames1[t][e], frames2[t][e])
            assert samples1[t][e] == samples2[t][e]
            assert isinstance(samples1[t][e], Ring2Sample)
            assert samples1[t][e].valid
            assert samples1[t][e].native_frame == t + 1
    print("PASS determinism")


def test_savestate_roundtrip() -> None:
    fleet = MockFleet(1, seed=3, obs_size=OBS)
    _run(fleet, [_act(FULL_E)] * 6 + [_act(FULL_N)] * 4)
    payload = fleet.capture(0)
    cont = ([_act(FULL_E, a=True)] * 4 + [_act(21)] * 5
            + [_act(FULL_E)] * 6)
    frames1, samples1 = _run(fleet, cont)
    fleet.restore(0, payload)
    frames2, samples2 = _run(fleet, cont)
    for t in range(len(cont)):
        assert np.array_equal(frames1[t][0], frames2[t][0])
        assert samples1[t][0] == samples2[t][0]
    print("PASS savestate roundtrip")


def test_hazard_death_edge_and_respawn() -> None:
    fleet = MockFleet(1, seed=5, obs_size=OBS)
    _place(fleet, 0, x=1700.0, z=500.0)
    _, samples = _run(fleet, [_act(FULL_E)] * 16)
    flags = [s[0].is_death_anim for s in samples]
    assert flags[0] is False                 # 1750.8: not in the strip yet
    assert True in flags
    first = flags.index(True)                # the rising edge
    assert flags[first - 1] is False
    assert flags[first:first + 8] == [True] * 8
    assert flags[first + 8] is False
    frozen_x = samples[first][0].x
    assert 1800.0 <= frozen_x <= 2200.0      # died IN the strip
    for t in range(first, first + 8):        # position frozen during anim
        assert samples[t][0].x == frozen_x
        assert samples[t][0].z == samples[first][0].z
    respawn = samples[first + 8][0]
    assert (respawn.x, respawn.z) == SPAWN_A
    assert respawn.level_id == 16
    print("PASS hazard death edge and respawn")


def test_jump_clears_hazard_where_walking_dies() -> None:
    fleet = MockFleet(1, seed=5, obs_size=OBS)
    _place(fleet, 0, x=1700.0, z=500.0)
    _, samples = _run(fleet, [_act(FULL_E, a=True)] + [_act(FULL_E)] * 5)
    assert not any(s[0].is_death_anim for s in samples)
    assert samples[-1][0].x > 2200.0         # crossed the lethal strip
    print("PASS jump clears hazard")


def test_portal_changes_scene() -> None:
    fleet = MockFleet(1, seed=9, obs_size=OBS)
    _, samples = _run(fleet, [_act(FULL_E)] * 60)   # spawn z is in the gap
    levels = [s[0].level_id for s in samples]
    assert 5 in levels
    first = levels.index(5)
    assert all(lv == 16 for lv in levels[:first])
    assert all(lv == 5 for lv in levels[first:])
    entry = samples[first][0]
    assert entry.area_id == 1
    assert (entry.x, entry.z) == ENTRY_B
    assert not any(s[0].is_death_anim for s in samples)
    print("PASS portal changes scene")


def test_star_counts_once_and_returns_on_restore() -> None:
    fleet = MockFleet(1, seed=13, obs_size=OBS)
    payload = _place(fleet, 0, scene="B", x=ENTRY_B[0], z=ENTRY_B[1])

    def yellow(frame: np.ndarray) -> bool:
        return bool(np.all(frame == np.array(STAR_RGB, np.uint8),
                           axis=-1).any())

    frames, samples = _run(fleet, [NEUTRAL] + [_act(FULL_E)] * 55)
    stars = [s[0].star_count for s in samples]
    assert stars[0] == 0
    assert yellow(frames[0][0])              # the star is on screen
    assert stars[-1] == 1
    first = stars.index(1)
    assert stars[first:] == [1] * (len(stars) - first)   # once, exactly
    assert not yellow(frames[-1][0])         # and gone from the render
    fleet.restore(0, payload)                # a restore brings it back
    frames2, samples2 = _run(fleet, [NEUTRAL] + [_act(FULL_E)] * 55)
    assert yellow(frames2[0][0])
    assert samples2[0][0].star_count == 0
    assert samples2[-1][0].star_count == 1
    print("PASS star counts once and returns on restore")


def test_walls_clamp() -> None:
    fleet = MockFleet(1, seed=1, obs_size=OBS)
    _place(fleet, 0, x=3900.0, z=3900.0)
    _, samples = _run(fleet, [_act(FULL_N)] * 4 + [_act(FULL_E)] * 4)
    for s in samples:
        assert 0.0 <= s[0].x <= 4000.0
        assert 0.0 <= s[0].z <= 4000.0
    assert samples[3][0].z == 4000.0
    assert samples[-1][0].x == 4000.0
    print("PASS walls clamp")


def test_fleet_contract() -> None:
    default = MockFleet(1, seed=0)
    assert default.step([NEUTRAL])[0].frame.shape == (96, 96, 3)
    alias = MockFleet(1, seed=0, obs=48)     # the design's other spelling
    assert alias.step([NEUTRAL])[0].frame.shape == (48, 48, 3)
    fleet = MockFleet(2, seed=0, obs_size=OBS)
    assert fleet.size == 2
    try:
        fleet.step([NEUTRAL])
        raise AssertionError("wrong action count must raise")
    except ValueError:
        pass
    fleet.step([NEUTRAL, NEUTRAL])
    fleet.reset_power(0)                     # fresh file: counters zeroed
    steps = fleet.step([NEUTRAL, NEUTRAL])
    assert steps[0].sample.native_frame == 1   # reboot rewound its clock
    assert steps[1].sample.native_frame == 2   # the other env kept its own
    fleet.close()
    try:
        fleet.step([NEUTRAL, NEUTRAL])
        raise AssertionError("step after close must raise")
    except RuntimeError:
        pass
    print("PASS fleet contract")


def test_adapter_and_reset_script_contract() -> None:
    adapter = MockAdapter()
    assert isinstance(adapter, GameAdapter)
    assert adapter.name == "mock"
    assert adapter.counter_names == ("stars",)
    assert adapter.channel_names == ("x", "y", "z")
    assert adapter.policy_action_mask == {"Start": 0}

    sample = Ring2Sample(valid=True, native_frame=7, level_id=16, area_id=1,
                         star_count=2, x=1.5, y=0.0, z=3.5, is_paused=False,
                         is_death_anim=False, game_complete=False)
    state = adapter.read(sample)
    assert state.valid and state.in_world and state.alive and not state.frozen
    assert state.position == (1.5, 0.0, 3.5)
    assert state.counters == (2,)
    assert state.scene == (16, 1)
    dead = adapter.read(Ring2Sample(
        valid=True, native_frame=8, level_id=5, area_id=1, star_count=2,
        x=0.0, y=0.0, z=0.0, is_paused=False, is_death_anim=True,
        game_complete=False))
    assert not dead.alive and dead.in_world
    title = adapter.read(Ring2Sample(
        valid=True, native_frame=9, level_id=1, area_id=1, star_count=0,
        x=0.0, y=0.0, z=0.0, is_paused=False, is_death_anim=False,
        game_complete=False))
    assert not title.in_world                # FIRST_PLAYABLE is 4
    missing = adapter.read(Ring2Sample.missing())
    assert not missing.valid and not missing.in_world

    script = adapter.new_reset_script(None)
    assert isinstance(script, TrivialScript)
    assert isinstance(script, ResetScript)
    assert hasattr(script, "seed")
    script.seed = 42 * 131 + 1               # the harness assigns this
    assert not script.done and not script.failed and script.ticks == 0
    assert script.act(state) == NEUTRAL
    assert not script.done
    assert script.act(state) == NEUTRAL
    assert script.done and not script.failed and script.ticks == 2
    script.reset()
    assert not script.done and script.ticks == 0
    print("PASS adapter and reset script contract")


if __name__ == "__main__":
    test_determinism()
    test_savestate_roundtrip()
    test_hazard_death_edge_and_respawn()
    test_jump_clears_hazard_where_walking_dies()
    test_portal_changes_scene()
    test_star_counts_once_and_returns_on_restore()
    test_walls_clamp()
    test_fleet_contract()
    test_adapter_and_reset_script_contract()
    print("ALL PASS mind mockworld")
