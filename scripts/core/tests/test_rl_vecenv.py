"""GOLDEN — rl.vecenv: the per-instance phase machine, on a fake fleet.

The real fleet is native processes; this drives the same code with a
scripted pool so every branch that is rare live -- a process restart
mid-episode, a savestate restore, a reset script that fails -- is
exercised every time the suite runs.
"""

from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from rl.adapter import GameState  # noqa: E402
from rl.config import Config  # noqa: E402
from rl.ring2 import PolicyObservation, Ring2Error  # noqa: E402
from rl.vecenv import (  # noqa: E402
    PHASE_ANCHOR, PHASE_DEAD, PHASE_DONE, PHASE_LOAD, PHASE_PLAY,
    EpisodeStart, VecEnv, downscale)

SCENE = (16, 1)


@dataclass
class FakeResult:
    instance_id: int
    generation: int
    loss_mask: float
    pixels: object
    restarted: bool = False
    replacement_boot_lineage_id: object = None
    controller_state: object = None
    environment_seed: int = 0
    boot_lineage_id: object = None


def FakeTelem(level=1, area=1, x=0.0, y=0.0, z=0.0, stars=0, death=False,
              paused=False, frame=0) -> bytes:
    """Real TELEMv1 wire bytes, so the fleet exercises the real parser."""

    import struct

    from sm64rl.env.telemetry import (
        TELEMV1_FLAG_DEATH_ANIM, TELEMV1_FLAG_PAUSED)

    flags = (TELEMV1_FLAG_PAUSED if paused else 0) \
        | (TELEMV1_FLAG_DEATH_ANIM if death else 0)
    return struct.Struct("<IhhBBhfff").pack(
        frame, level, area, flags, 0, stars, x, y, z)


class FakePool:
    """A scripted fleet. `script(step, index)` returns a FakeTelem or None."""

    def __init__(self, size, telemetry_callback, script):
        self.size = size
        self.tap = telemetry_callback
        self.script = script
        self.step_index = 0
        self.generation = [0] * size
        self.restart_next: set[int] = set()
        self.saved: dict[int, bytes] = {}
        self.loads: list[tuple[int, bytes]] = []
        self.closed = False

    def start(self):
        return self

    def close(self):
        self.closed = True

    def step(self, controls):
        assert len(controls) == self.size
        results = []
        for index in range(self.size):
            telem = self.script(self.step_index, index)
            restarted = index in self.restart_next
            if restarted:
                self.generation[index] += 1
            if telem is None:
                results.append(FakeResult(index, self.generation[index], 0.0,
                                          None, restarted=restarted,
                                          replacement_boot_lineage_id=(
                                              object() if restarted else None)))
                continue
            self.tap(index, None, telem)
            results.append(FakeResult(
                index, self.generation[index], 1.0,
                np.full((240, 320, 3), index + 1, dtype=np.uint8),
                restarted=restarted,
                replacement_boot_lineage_id=object() if restarted else None))
        self.restart_next.clear()
        self.step_index += 1
        return tuple(results)

    def capture_slot(self, index):
        payload = f"state-{index}-{self.step_index}".encode()
        self.saved[index] = payload
        return payload

    def restore_slot(self, index, payload):
        self.loads.append((index, payload))


class ScriptAdapter:
    """Adapter over the fake telemetry -- same shape as the SM64 one."""

    name = "fake"
    counter_names = ("stars",)
    channel_names = ("x", "y", "z")

    def __init__(self, config):
        self.config = config

    def read(self, sample):
        if not sample.valid:
            return GameState.invalid()
        return GameState(
            valid=True, position=(sample.x, sample.y, sample.z),
            counters=(sample.star_count,),
            scene=(sample.level_id, sample.area_id),
            alive=not sample.is_death_anim, frozen=sample.is_paused,
            in_world=sample.level_id >= 4)

    def new_reset_script(self, config):
        return FakeReset()


class FakeReset:
    """In the world after two decisions; can be told to fail."""

    def __init__(self, fail=False):
        self.fail = fail
        self.reset()

    def reset(self):
        self._done = False
        self._failed = False
        self._ticks = 0
        self.resets = getattr(self, "resets", -1) + 1

    @property
    def done(self):
        return self._done

    @property
    def failed(self):
        return self._failed

    @property
    def ticks(self):
        return self._ticks

    def report(self):
        return {"ticks": self._ticks, "resets": self.resets}

    def act(self, state):
        from rl.games.sm64 import NEUTRAL_ACTION
        self._ticks += 1
        if self.fail:
            self._failed = True
            self._done = True
        elif state.valid and state.in_world:
            self._done = True
        return NEUTRAL_ACTION


def build(script, *, n_envs=2, episode_source="savestate",
          start_provider=None, max_episode_ticks=6, root=None, **overrides):
    config = Config(n_envs=n_envs, obs_size=32, reward_step_cost=0.0,
                    reward_novelty_weight=0.0, **overrides)
    pools = {}

    def factory(*, root, size, telemetry_callback, config):
        pool = FakePool(size, telemetry_callback, script)
        pools["pool"] = pool
        return pool

    env = VecEnv(config, ScriptAdapter(config), root=Path(root),
                 n_envs=n_envs, episode_source=episode_source,
                 start_provider=start_provider,
                 max_episode_ticks=max_episode_ticks, pool_factory=factory)
    return env, pools


def in_world(step, index):
    """Title for two decisions, then standing in the world."""

    if step < 2:
        return FakeTelem(level=1, frame=step)
    return FakeTelem(level=16, x=float(step * 10), frame=step)


def test_downscale() -> None:
    frame = np.random.default_rng(0).integers(
        0, 255, (240, 320, 3), dtype=np.uint8)
    small = downscale(frame, 96)
    assert small.shape == (96, 96, 3) and small.dtype == np.uint8
    PolicyObservation(small)


def test_anchor_then_play() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        env, pools = build(in_world, root=tmp)
        env.start()
        batch = env.step(None)
        assert batch.phase == (PHASE_ANCHOR, PHASE_ANCHOR)
        assert not batch.valid.any()
        try:
            batch.telemetry.open("nobody")
        except Ring2Error:
            pass
        else:
            raise AssertionError("telemetry opened without a declared consumer")

        # The script acts on the PREVIOUS decision's telemetry, so it
        # finishes one decision after the world first appears.
        for _ in range(6):
            batch = env.step(None)
            if env.phases() == (PHASE_LOAD, PHASE_LOAD):
                break
        assert env.phases() == (PHASE_LOAD, PHASE_LOAD), env.phases()
        assert pools["pool"].saved, "the boot anchor was never captured"

        # One step does the LOADB, applies neutral, and the frame that
        # comes back IS the first observation of episode 0.
        batch = env.step(None)
        assert len(pools["pool"].loads) == 2
        assert batch.is_first.all() and batch.valid.all()
        assert env.phases() == (PHASE_PLAY, PHASE_PLAY)
        assert batch.obs[0].pixels.shape == (32, 32, 3)
        assert all("episode_begin" in info for info in batch.info)
        env.close()
        assert pools["pool"].closed


def test_episode_timeout_and_restart_cycle() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        env, pools = build(in_world, max_episode_ticks=3, root=tmp)
        env.start()
        ends = 0
        for _ in range(24):
            batch = env.step(None)
            ends += sum(1 for info in batch.info if "episode_end" in info)
        assert ends >= 2, ends
        assert env.savestate_loads >= 2


def test_terminal_death_ends_the_episode() -> None:
    def script(step, index):
        if step < 2:
            return FakeTelem(level=1)
        if step == 8:
            return FakeTelem(level=16, x=50.0, death=True)
        return FakeTelem(level=16, x=float(step))

    with tempfile.TemporaryDirectory() as tmp:
        env, _pools = build(script, max_episode_ticks=100, root=tmp)
        env.start()
        seen = None
        for _ in range(12):
            batch = env.step(None)
            for info in batch.info:
                if "episode_end" in info:
                    seen = info["episode_end"]
        assert seen is not None and seen["reason"] == "death"
        assert seen["terminated"] is True


def test_restart_censors_the_episode_and_re_anchors() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        env, pools = build(in_world, max_episode_ticks=100, root=tmp)
        env.start()
        for _ in range(6):
            env.step(None)
        assert env.phases()[0] == PHASE_PLAY
        pools["pool"].restart_next.add(0)
        batch = env.step(None)
        assert "episode_censored" in batch.info[0]
        assert env.phases()[0] == PHASE_ANCHOR
        assert env.restarts == 1
        assert env.instances[0].anchor is None
        # and it comes back on its own
        for _ in range(6):
            env.step(None)
        assert env.phases()[0] == PHASE_PLAY


def test_masked_steps_produce_nothing() -> None:
    def script(step, index):
        if step in (3, 4):
            return None
        return in_world(step, index)

    with tempfile.TemporaryDirectory() as tmp:
        env, _pools = build(script, root=tmp)
        env.start()
        for step in range(6):
            batch = env.step(None)
            if step in (3, 4):
                assert not batch.valid.any()
                assert all(o is None for o in batch.obs)


def test_single_source_runs_one_episode_then_stops() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        env, pools = build(in_world, episode_source="single",
                           max_episode_ticks=4, root=tmp)
        env.start()
        for _ in range(20):
            env.step(None)
        assert env.phases() == (PHASE_DONE, PHASE_DONE), env.phases()
        assert not pools["pool"].loads, "a claim run loaded a savestate"


def test_failing_reset_script_marks_the_instance_dead() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        env, _pools = build(in_world, n_envs=1, root=tmp)
        env.scripts[0] = FakeReset(fail=True)
        env.start()
        for _ in range(10):
            env.step(None)
        assert env.phases() == (PHASE_DEAD,), env.phases()


def test_start_provider_supplies_payload_and_target() -> None:
    from rl.reward import Target

    seen = []

    def provider(index):
        seen.append(index)
        return EpisodeStart(payload=b"ring-state", task_id="t1",
                            ring_id="r1",
                            target=Target((900.0, 0.0, 0.0), SCENE, "probe"))

    with tempfile.TemporaryDirectory() as tmp:
        env, pools = build(in_world, max_episode_ticks=3,
                           start_provider=provider, root=tmp)
        env.start()
        begun = None
        for _ in range(14):
            batch = env.step(None)
            for info in batch.info:
                if "episode_begin" in info and info["episode_begin"]["ring_id"] \
                        == "r1":
                    begun = info["episode_begin"]
        assert seen, "the start provider was never consulted"
        assert begun is not None and begun["task_id"] == "t1"
        assert (0, b"ring-state") in pools["pool"].loads


def test_reaching_the_target_is_carried_into_the_episode_summary() -> None:
    """A reach task must be able to SUCCEED, not just accrue shaping.

    Arrival no longer ends the episode (a nominated target is a place to
    act FROM), so the success bit has to survive to the timeout that
    does end it -- otherwise the Director's posterior would silently
    read every reached target as a failure.
    """

    from rl.reward import Target

    target = Target((90.0, 0.0, 0.0), SCENE, "ring:probe@1")

    def script(step, index):
        if step < 2:
            return FakeTelem(level=1)
        if step >= 6:
            return FakeTelem(level=16, x=90.0)      # standing on it
        return FakeTelem(level=16, x=0.0)

    with tempfile.TemporaryDirectory() as tmp:
        env, _pools = build(
            script, n_envs=1, max_episode_ticks=8, root=tmp,
            start_provider=lambda index: EpisodeStart(
                payload=b"s", target=target, task_id="reach-01",
                ring_id="r1"))
        env.start()
        ended = None
        for _ in range(14):
            batch = env.step(None)
            for info in batch.info:
                if "episode_end" in info and ended is None:
                    ended = info["episode_end"]
        assert ended is not None, "the episode never ended"
        assert ended["reason"] == "timeout", ended
        assert ended["success"] is True and ended["reached_target"] is True
        assert ended["task_id"] == "reach-01"
        assert ended["closest_distance"] is not None
        assert ended["closest_distance"] < 1.0


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_vecenv")
