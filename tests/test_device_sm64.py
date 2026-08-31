from __future__ import annotations

import os
from pathlib import Path
import subprocess
import struct
from threading import Event, RLock, Thread, current_thread
import time

import numpy as np
import pytest

import autodidact.device.sm64.adapter as sm64_adapter
from autodidact.contracts import Action, Observation
from autodidact.device import EpisodeAbortedError, ResetTier
from autodidact.device.sm64 import Sm64Device, Sm64Fleet
from ci_guards.acceptance import threshold
from sm64rl.backend2 import Sm64BridgeError, Sm64Process

_THREAD_TIMEOUT_S = 5.0


class _ObservedRLock:
    """Delegate lock that exposes an exact thread's acquisition attempt."""

    def __init__(self, delegate: RLock) -> None:
        self._delegate = delegate
        self._observed: dict[str, Event] = {}

    def observe(self, thread_name: str) -> Event:
        event = Event()
        self._observed[thread_name] = event
        return event

    def __enter__(self) -> _ObservedRLock:
        event = self._observed.get(current_thread().name)
        if event is not None:
            event.set()
        self._delegate.acquire()
        return self

    def __exit__(self, *_: object) -> None:
        self._delegate.release()


class _FakeProcess:
    def __init__(
        self,
        *,
        frame_shape: tuple[int, int, int] = (360, 640, 3),
        fail_on_act: int | None = None,
        close_failures: int = 0,
    ) -> None:
        self.frame_shape = frame_shape
        self.fail_on_act = fail_on_act
        self.close_failures = close_failures
        self.close_calls = 0
        self.alive = False
        self.process_alive = False
        self.tick = 0
        self.sequence = 0
        self.calls: list[tuple[int, int, int, int]] = []
        self.save_payload: bytes | None = None

    def start(self) -> dict[str, object]:
        self.alive = True
        self.process_alive = True
        return {"type": "hello"}

    def close(self) -> None:
        self.close_calls += 1
        if self.close_calls <= self.close_failures:
            return
        self.alive = False
        self.process_alive = False

    def act_frame(
        self,
        stick_x: int,
        stick_y: int,
        buttons: int,
        repeat: int = 1,
    ) -> tuple[np.ndarray, int, int]:
        next_call = len(self.calls) + 1
        if self.fail_on_act == next_call:
            raise ConnectionError("synthetic native crash")
        self.calls.append((stick_x, stick_y, buttons, repeat))
        self.tick += repeat
        self.sequence += 1
        height, width, _channels = self.frame_shape
        y = np.arange(height, dtype=np.uint16)[:, None]
        x = np.arange(width, dtype=np.uint16)[None, :]
        frame = np.empty(self.frame_shape, dtype=np.uint8)
        frame[..., 0] = (x + self.tick) % 256
        frame[..., 1] = (y + buttons) % 256
        frame[..., 2] = (stick_x - stick_y + self.tick) % 256
        return frame, self.tick, self.sequence

    def save_blob(self) -> bytes:
        if self.save_payload is not None:
            return self.save_payload
        return struct.pack("<I", self.tick)

    def load_blob(self, data: bytes) -> dict[str, object]:
        (self.tick,) = struct.unpack("<I", data)
        return {"type": "obs"}


class _FakeFactory:
    def __init__(
        self,
        *,
        fail_first_generation: bool = False,
        close_failures_by_instance: dict[int, int] | None = None,
    ) -> None:
        self.fail_first_generation = fail_first_generation
        self.close_failures_by_instance = dict(close_failures_by_instance or {})
        self.created: list[_FakeProcess] = []
        self.created_by_instance: dict[int, _FakeProcess] = {}

    def __call__(
        self, instance_id: int, generation: int, directory: Path
    ) -> _FakeProcess:
        del directory
        process = _FakeProcess(
            fail_on_act=(2 if self.fail_first_generation and generation == 0 else None),
            close_failures=self.close_failures_by_instance.get(instance_id, 0),
        )
        self.created.append(process)
        self.created_by_instance[instance_id] = process
        return process


class _FakeLease:
    def __init__(self) -> None:
        self.active = False
        self.close_calls = 0

    def acquire(self) -> "_FakeLease":
        self.active = True
        return self

    def close(self) -> None:
        self.close_calls += 1
        self.active = False


class _StubbornPopen:
    """Process double that survives one terminate/kill close sequence."""

    def __init__(self) -> None:
        self.alive = True
        self.kill_calls = 0

    def poll(self) -> int | None:
        return None if self.alive else 0

    def terminate(self) -> None:
        return None

    def kill(self) -> None:
        self.kill_calls += 1
        if self.kill_calls >= 2:
            self.alive = False

    def wait(self, timeout: float) -> int:
        if self.alive:
            raise subprocess.TimeoutExpired("stubborn-sm64", timeout)
        return 0


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _neutral(chunk_len: int = 1) -> Action:
    return Action(stick=(0.0, 0.0), buttons=0, chunk_len=chunk_len)


def test_device_emits_only_the_closed_observation_contract(tmp_path: Path) -> None:
    factory = _FakeFactory()
    device = Sm64Device(
        0,
        tmp_path,
        process_factory=factory,
        sleep=lambda _seconds: None,
    ).start()
    try:
        observation = device.read()
        assert isinstance(observation, Observation)
        assert set(observation.model_dump()) == {
            "frame_u8",
            "frame_hi_u8",
            "audio_i16",
            "t_game_ms",
        }
        assert observation.frame_u8.shape == (90, 160, 3)
        assert observation.frame_u8.dtype == np.uint8
        assert observation.frame_hi_u8 is not None
        assert observation.frame_hi_u8.shape == (360, 640, 3)
        assert observation.audio_i16 is None
        assert not observation.frame_u8.flags.writeable
        assert not observation.frame_hi_u8.flags.writeable

        device.write(Action(stick=(1.0, -1.0), buttons=0x8000, chunk_len=3))
        assert factory.created[0].calls[-1] == (127, -127, 0x8000, 3)
        assert isinstance(device.read(), Observation)
        with pytest.raises(TypeError):
            device.write(object())  # type: ignore[arg-type]
    finally:
        device.close()


def test_exclusive_anchor_capture_blocks_device_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = Sm64Device(
        0,
        tmp_path,
        process_factory=_FakeFactory(),
        sleep=lambda _seconds: None,
    ).start()
    observed_lock = _ObservedRLock(device._lock)
    monkeypatch.setattr(device, "_lock", observed_lock)
    write_attempted = observed_lock.observe("writer")
    write_finished = Event()
    write_errors: list[BaseException] = []

    def write() -> None:
        try:
            device.write(_neutral())
        except BaseException as error:
            write_errors.append(error)
        finally:
            write_finished.set()

    writer = Thread(target=write, name="writer")
    try:
        with device.exclusive_anchor_capture():
            # Capture calls remain reentrant on the owning thread.
            assert isinstance(device.read(), Observation)
            writer.start()
            assert write_attempted.wait(_THREAD_TIMEOUT_S)
            assert not write_finished.is_set()

        writer.join(_THREAD_TIMEOUT_S)
        assert not writer.is_alive()
        assert write_finished.is_set()
        assert write_errors == []
    finally:
        device.close()


def test_save_restore_replays_pixel_identical_branch(tmp_path: Path) -> None:
    device = Sm64Device(
        0,
        tmp_path,
        process_factory=_FakeFactory(),
        sleep=lambda _seconds: None,
    ).start()
    try:
        device.write(Action(stick=(0.5, 0.25), buttons=1, chunk_len=3))
        slot = device.save_state()
        device.write(_neutral())
        expected = device.read().frame_u8.copy()

        device.write(Action(stick=(-0.5, 0.0), buttons=2, chunk_len=7))
        device.reset(ResetTier.A, slot)
        restored = device.read()
        assert np.array_equal(restored.frame_u8, expected)
        assert restored.frame_hi_u8 is not None
        with pytest.raises(TypeError):
            # MappingProxyType makes capability mutation fail closed.
            device.caps()["adapter"] = "other"  # type: ignore[index]
    finally:
        device.close()


def test_exclusive_anchor_restore_executes_one_canonical_four_tick_action(
    tmp_path: Path,
) -> None:
    factory = _FakeFactory()
    device = Sm64Device(
        0,
        tmp_path / "runtime",
        process_factory=factory,
        sleep=lambda _seconds: None,
    ).start()
    anchor_path = tmp_path / "anchor.state"
    try:
        device.write(Action(stick=(0.5, 0.25), buttons=1, chunk_len=3))
        saved = device.read()
        device.save_anchor(anchor_path)
        device.write(Action(stick=(-0.5, 0.0), buttons=2, chunk_len=7))

        with device.exclusive_anchor_capture():
            device.restore_anchor(anchor_path)
            restored = device.read()

        assert factory.created[0].calls[-1] == (0, 0, 0, 4)
        assert restored.t_game_ms - saved.t_game_ms in {133, 134}
        assert restored.frame_hi_u8 is not None

        # The canonical render is scoped to an in-episode publication. Normal
        # between-episode restoration retains its one-tick observation render.
        device.write(_neutral(7))
        device.restore_anchor(anchor_path)
        assert factory.created[0].calls[-1] == (0, 0, 0, 1)
    finally:
        device.close()


def test_durable_anchor_survives_a_new_device_and_caches_tier_a_slot(
    tmp_path: Path,
) -> None:
    factory = _FakeFactory()
    anchor_path = tmp_path / "anchors" / "bob-omb.state"
    anchor_path.parent.mkdir()

    first = Sm64Device(
        0,
        tmp_path / "runtime-first",
        process_factory=factory,
        sleep=lambda _seconds: None,
    ).start()
    try:
        first.write(Action(stick=(0.5, -0.25), buttons=3, chunk_len=5))
        saved_slot = first.save_anchor(anchor_path)
        assert isinstance(saved_slot, str)
        assert anchor_path.is_file()

        first.write(_neutral())
        expected = first.read()
        expected_pixels = expected.frame_u8.copy()
        first.write(Action(stick=(-1.0, 1.0), buttons=7, chunk_len=4))
        first.reset(ResetTier.A, saved_slot)
        expected_restore = first.read()
        expected_hi_pixels = expected_restore.frame_hi_u8
        assert expected_hi_pixels is not None
        expected_hi_pixels = expected_hi_pixels.copy()
        assert np.array_equal(expected_restore.frame_u8, expected_pixels)
    finally:
        first.close()

    second = Sm64Device(
        0,
        tmp_path / "runtime-second",
        process_factory=factory,
        sleep=lambda _seconds: None,
    ).start()
    try:
        restored_slot = second.restore_anchor(anchor_path)
        restored = second.read()
        assert isinstance(restored_slot, str)
        assert np.array_equal(restored.frame_u8, expected_pixels)
        assert restored.frame_hi_u8 is not None
        assert np.array_equal(restored.frame_hi_u8, expected_hi_pixels)
        assert restored.t_game_ms == expected.t_game_ms

        second.write(Action(stick=(-0.5, 0.75), buttons=9, chunk_len=6))
        second.reset(ResetTier.A, restored_slot)
        assert np.array_equal(second.read().frame_u8, expected_pixels)
    finally:
        second.close()


def test_anchor_files_fail_closed_on_bad_paths_and_payload_sizes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = _FakeFactory()
    device = Sm64Device(
        0,
        tmp_path / "runtime",
        process_factory=factory,
        sleep=lambda _seconds: None,
    ).start()
    try:
        existing = tmp_path / "existing.state"
        existing.write_bytes(b"owned by caller")
        with pytest.raises(FileExistsError):
            device.save_anchor(existing)
        assert existing.read_bytes() == b"owned by caller"

        with pytest.raises(ValueError, match="cannot be empty"):
            device.save_anchor("")
        with pytest.raises(FileNotFoundError):
            device.save_anchor(tmp_path / "missing" / "anchor.state")
        with pytest.raises(FileNotFoundError):
            device.restore_anchor(tmp_path / "missing.state")
        with pytest.raises(ValueError, match="regular file"):
            device.restore_anchor(tmp_path)

        empty = tmp_path / "empty.state"
        empty.touch()
        with pytest.raises(ValueError, match="empty"):
            device.restore_anchor(empty)

        monkeypatch.setattr(sm64_adapter, "_MAX_ANCHOR_BYTES", 3)
        oversized = tmp_path / "oversized.state"
        oversized.write_bytes(b"four")
        with pytest.raises(ValueError, match="exceeds"):
            device.restore_anchor(oversized)

        factory.created[0].save_payload = b"four"
        rejected = tmp_path / "rejected.state"
        with pytest.raises(ValueError, match="exceeds"):
            device.save_anchor(rejected)
        assert not rejected.exists()
        assert not tuple(tmp_path.glob("*.partial"))
    finally:
        device.close()


def test_native_failure_restarts_instance_and_aborts_episode(tmp_path: Path) -> None:
    factory = _FakeFactory(fail_first_generation=True)
    device = Sm64Device(
        0,
        tmp_path,
        process_factory=factory,
        sleep=lambda _seconds: None,
    ).start()
    try:
        with pytest.raises(EpisodeAbortedError) as raised:
            device.write(_neutral())
        assert raised.value.instance_id == 0
        assert device.crash_count == 1
        assert device.generation == 1
        assert device.active
        assert isinstance(device.read(), Observation)
    finally:
        device.close()


def test_backend_close_retains_a_surviving_process_for_exact_retry(
    tmp_path: Path,
) -> None:
    native = Sm64Process(tmp_path, executable=tmp_path / "unused-sm64.exe")
    process = _StubbornPopen()
    lease = _FakeLease().acquire()
    native.proc = process  # type: ignore[assignment]
    native._lease = lease  # type: ignore[assignment]

    with pytest.raises(Sm64BridgeError, match="ownership was retained"):
        native.close()

    assert native.proc is process
    assert native._lease is lease
    assert lease.active
    assert lease.close_calls == 0

    native.close()
    assert native.proc is None
    assert native._lease is None
    assert not lease.active
    assert lease.close_calls == 1


def test_device_close_retains_a_surviving_process_and_retries_same_handle(
    tmp_path: Path,
) -> None:
    factory = _FakeFactory(close_failures_by_instance={0: 1})
    device = Sm64Device(
        0,
        tmp_path,
        process_factory=factory,
        sleep=lambda _seconds: None,
    ).start()
    process = factory.created[0]

    with pytest.raises(RuntimeError, match="ownership was retained"):
        device.close()

    assert device._process is process
    assert device.active
    assert process.close_calls == 1

    device.close()
    assert device._process is None
    assert not device.active
    assert process.close_calls == 2


def test_crash_refuses_replacement_until_failed_process_is_proven_dead(
    tmp_path: Path,
) -> None:
    factory = _FakeFactory(
        fail_first_generation=True,
        close_failures_by_instance={0: 1},
    )
    device = Sm64Device(
        0,
        tmp_path,
        process_factory=factory,
        sleep=lambda _seconds: None,
    ).start()
    process = factory.created[0]

    with pytest.raises(RuntimeError, match="replacement was refused"):
        device.write(_neutral())

    assert factory.created == [process]
    assert device.generation == 0
    assert device._process is process
    assert process.process_alive

    device.close()
    assert not process.process_alive


def test_speed_control_paces_game_time_without_changing_action_chunk(
    tmp_path: Path,
) -> None:
    clock = _FakeClock()
    factory = _FakeFactory()
    device = Sm64Device(
        0,
        tmp_path,
        process_factory=factory,
        speed_x=4.0,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    ).start()
    try:
        device.write(_neutral(chunk_len=30))
        assert clock.now == pytest.approx(0.25)
        assert factory.created[0].calls[-1][-1] == 30
        device.set_speed(2.0)
        device.write(_neutral(chunk_len=30))
        assert clock.now == pytest.approx(0.75)
        with device.certified_boot_pacing(4.0):
            assert device.speed_x == 2.0
            device.write(_neutral(chunk_len=30))
            assert clock.now == pytest.approx(1.0)
        assert device.speed_x == 2.0
        device.write(_neutral(chunk_len=30))
        assert clock.now == pytest.approx(1.5)
    finally:
        device.close()


def test_twelve_instance_fleet_batches_independent_devices(tmp_path: Path) -> None:
    instances = int(threshold("device_sm64", "instances"))
    factory = _FakeFactory()
    fleet = Sm64Fleet(
        tmp_path,
        repo_root=tmp_path,
        instances=instances,
        keyframe_interval_ms=1,
        process_factory=factory,
        lease_factory=_FakeLease,
    ).start()
    try:
        observations = fleet.step(tuple(_neutral(3) for _ in range(instances)))
        assert len(observations) == instances
        assert len(fleet.devices) == instances
        assert all(isinstance(item, Observation) for item in observations)
        assert all(item.frame_hi_u8 is not None for item in observations)
        slots = fleet.save_states()
        assert len(slots) == instances
        restored = fleet.restore_states(slots)
        assert len(restored) == instances
    finally:
        fleet.close()


def test_fleet_retains_failed_device_handles_and_batch_lease_for_retry(
    tmp_path: Path,
) -> None:
    factory = _FakeFactory(close_failures_by_instance={0: 1})
    fleet = Sm64Fleet(
        tmp_path,
        repo_root=tmp_path,
        instances=2,
        process_factory=factory,
        lease_factory=_FakeLease,
    ).start()
    lease = fleet._lease
    assert isinstance(lease, _FakeLease)

    with pytest.raises(RuntimeError, match="retained for retry"):
        fleet.close()

    assert fleet.active
    assert tuple(device.instance_id for device in fleet.devices) == (0,)
    failed_process = factory.created_by_instance[0]
    successful_process = factory.created_by_instance[1]
    assert fleet.devices[0]._process is failed_process
    assert failed_process.process_alive
    assert not successful_process.process_alive
    assert lease.active
    assert lease.close_calls == 0

    fleet.close()
    assert not fleet.active
    assert fleet.devices == ()
    assert not failed_process.process_alive
    assert lease.close_calls == 1


_RUN_NATIVE = os.environ.get("AUTODIDACT_NATIVE_ACCEPTANCE") == "1"


@pytest.mark.skipif(
    not _RUN_NATIVE,
    reason="set AUTODIDACT_NATIVE_ACCEPTANCE=1 for the 12-instance native soak",
)
def test_native_device_sm64_acceptance(tmp_path: Path) -> None:
    """Run §4.1 literally against the attested local pixel executable."""

    instances = int(threshold("device_sm64", "instances"))
    soak_seconds = float(threshold("device_sm64", "soak_seconds"))
    max_crashes = int(threshold("device_sm64", "max_crashes"))
    min_speed_x = float(threshold("device_sm64", "min_speed_x"))
    max_frame_lag = int(threshold("device_sm64", "save_restore_max_frame_lag"))
    action = _neutral(chunk_len=30)

    fleet = Sm64Fleet(
        tmp_path / "native",
        instances=instances,
        speed_x=min_speed_x * 1.25,
    ).start()
    try:
        observations = fleet.observations()
        assert len(observations) == instances
        assert all(
            set(item.model_dump())
            == {"frame_u8", "frame_hi_u8", "audio_i16", "t_game_ms"}
            for item in observations
        )
        assert all(item.frame_u8.shape == (90, 160, 3) for item in observations)
        assert all(
            item.frame_hi_u8 is not None and item.frame_hi_u8.shape == (360, 640, 3)
            for item in observations
        )
        # A fresh port boot begins with legitimate black frames. Advance the
        # title sequence until the captured framebuffer contains rendered
        # content, proving this is not a shape-correct synthetic placeholder.
        for _ in range(10):
            if any(
                item.frame_hi_u8 is not None and np.ptp(item.frame_hi_u8) > 1
                for item in observations
            ):
                break
            observations = fleet.step(
                tuple(_neutral(chunk_len=3) for _ in range(instances))
            )
        assert any(
            item.frame_hi_u8 is not None and np.ptp(item.frame_hi_u8) > 1
            for item in observations
        )

        slots = fleet.save_states()
        expected: list[tuple[np.ndarray, ...]] = []
        for _ in range(max_frame_lag + 1):
            branch = fleet.step(tuple(_neutral() for _ in range(instances)))
            expected.append(tuple(item.frame_u8.copy() for item in branch))
        restored = fleet.restore_states(slots)
        observed_lag = next(
            (
                lag
                for lag, candidate in enumerate(expected)
                if all(
                    np.array_equal(item.frame_u8, reference)
                    for item, reference in zip(restored, candidate)
                )
            ),
            max_frame_lag + 1,
        )
        assert observed_lag <= max_frame_lag

        speed_start = fleet.observations()
        wall_start = time.perf_counter()
        while time.perf_counter() - wall_start < soak_seconds:
            fleet.step(tuple(action for _ in range(instances)))
        wall_elapsed = time.perf_counter() - wall_start
        speed_end = fleet.observations()
        measured_speed_x = tuple(
            (end.t_game_ms - start.t_game_ms) / (wall_elapsed * 1_000.0)
            for start, end in zip(speed_start, speed_end)
        )

        assert fleet.crash_count <= max_crashes
        assert min(measured_speed_x) >= min_speed_x
    finally:
        fleet.close()
