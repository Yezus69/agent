from __future__ import annotations

from dataclasses import replace
import hashlib
from io import BytesIO
import json
from pathlib import Path
from threading import Event, Thread

from PIL import Image
import pytest
import yaml

from autodidact.contracts import Action
from autodidact.orchestrator.boot import (
    BootCertification,
    BootEvidenceRef,
    BootRecord,
    BootStep,
    UncertifiedBootRecordError,
    boot_executable_sha256,
    device_manifest_sha256,
    load_boot_record,
)
from autodidact.orchestrator.config import load_runtime_config
from autodidact.orchestrator.lifecycle import (
    FLOW_COUNTER_NAMES,
    CancellationToken,
    LifecycleCancelled,
    RuntimeCounters,
)
from autodidact.orchestrator.run import (
    RuntimeSmokeProbe,
    create_smoke_probe,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_CONFIG = REPO_ROOT / "configs" / "runs" / "sm64_m1.yaml"


def _certified_runtime_config(tmp_path: Path):
    config = load_runtime_config(RUNTIME_CONFIG)
    payload = config.boot_record.record.model_dump(mode="json")
    payload["steps"] = [
        BootStep(
            phase="menu",
            action=Action(stick=(0.0, 0.0), buttons=0, chunk_len=1),
        ).model_dump(mode="json")
    ]
    template = BootRecord.model_validate(payload)
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    references: list[dict[str, str]] = []
    for index in range(2):
        destination = BytesIO()
        Image.new("RGB", (160, 90), (index, index, index)).save(
            destination,
            format="PNG",
        )
        frame_payload = destination.getvalue()
        (frames_dir / f"{index:03d}.png").write_bytes(frame_payload)
        references.append(
            {
                "path": f"frames/{index:03d}.png",
                "sha256": hashlib.sha256(frame_payload).hexdigest(),
            }
        )
    device_sha256 = device_manifest_sha256({"adapter": config.game, "reset_tier": "A"})
    report = {
        "schema_version": 1,
        "game": template.game,
        "boot_executable_sha256": boot_executable_sha256(template),
        "device_manifest_sha256": device_sha256,
        "terminal_verifier_id": "smoke.menu-terminal/v1",
        "terminal_verifier_config_sha256": hashlib.sha256(
            b"smoke-verifier-v1"
        ).hexdigest(),
        "frames": references,
    }
    evidence_payload = json.dumps(
        report,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    evidence_path = tmp_path / "report.json"
    evidence_path.write_bytes(evidence_payload)
    certification = BootCertification(
        status="certified",
        executable_sha256=boot_executable_sha256(template),
        evidence=BootEvidenceRef(
            path=evidence_path.name,
            sha256=hashlib.sha256(evidence_payload).hexdigest(),
        ),
        device_manifest_sha256=device_sha256,
    )
    payload["certification"] = certification.model_dump(mode="json")
    source = tmp_path / "boot.yaml"
    source.write_text(
        yaml.safe_dump(BootRecord.model_validate(payload).model_dump(mode="json")),
        encoding="utf-8",
    )
    loaded = load_boot_record(source)
    return replace(
        config,
        boot_record_path=loaded.source_path,
        boot_record=loaded,
    )


def _uncertified_runtime_config(tmp_path: Path):
    config = load_runtime_config(RUNTIME_CONFIG)
    payload = config.boot_record.record.model_dump(mode="json")
    payload["certification"] = BootCertification(status="uncertified").model_dump(
        mode="json"
    )
    source = tmp_path / "uncertified-boot.yaml"
    source.write_text(
        yaml.safe_dump(BootRecord.model_validate(payload).model_dump(mode="json")),
        encoding="utf-8",
    )
    loaded = load_boot_record(source)
    return replace(
        config,
        boot_record_path=loaded.source_path,
        boot_record=loaded,
    )


def test_runtime_smoke_probe_exposes_only_injected_real_runtime_counters(
    tmp_path: Path,
) -> None:
    config = _certified_runtime_config(tmp_path)
    captured_cancellation: list[CancellationToken] = []
    captured_counters: list[RuntimeCounters] = []
    events: list[str] = []

    class Runtime:
        def start(self) -> None:
            events.append("start")

        def wait(self) -> None:
            events.append("wait")

        def stop(self) -> None:
            events.append("stop")

    def factory(selected, cancellation, counters):
        assert selected == config
        captured_cancellation.append(cancellation)
        captured_counters.append(counters)
        return Runtime()

    probe = RuntimeSmokeProbe(config, factory)
    with pytest.raises(RuntimeError, match="running runtime"):
        probe.snapshot()
    probe.start()
    counters = captured_counters[0]
    for name in FLOW_COUNTER_NAMES:
        counters.increment(name)
    assert dict(probe.snapshot()) == {name: 1 for name in FLOW_COUNTER_NAMES}
    probe.stop()
    probe.stop()
    assert events == ["start", "stop"]
    assert captured_cancellation[0].cancelled


def test_default_smoke_factory_loads_wired_runtime_without_starting_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AUTODIDACT_RUNTIME_CONFIG", raising=False)
    probe = create_smoke_probe()
    assert isinstance(probe, RuntimeSmokeProbe)
    with pytest.raises(RuntimeError, match="running runtime"):
        probe.snapshot()
    probe.stop()


def test_runtime_smoke_probe_refuses_uncertified_boot_before_factory(
    tmp_path: Path,
) -> None:
    invoked = False

    def factory(*_args):
        nonlocal invoked
        invoked = True
        raise AssertionError("uncertified boot reached the runtime factory")

    probe = RuntimeSmokeProbe(_uncertified_runtime_config(tmp_path), factory)
    with pytest.raises(UncertifiedBootRecordError, match="factory was not invoked"):
        probe.start()
    assert not invoked


def test_runtime_smoke_probe_cleans_up_a_partial_start(tmp_path: Path) -> None:
    config = _certified_runtime_config(tmp_path)
    events: list[str] = []

    class Runtime:
        def start(self) -> None:
            events.append("start")
            raise RuntimeError("startup failed")

        def wait(self) -> None:
            raise AssertionError("smoke probes do not call wait")

        def stop(self) -> None:
            events.append("stop")

    probe = RuntimeSmokeProbe(config, lambda *_args: Runtime())
    with pytest.raises(RuntimeError, match="startup failed"):
        probe.start()
    probe.stop()
    assert events == ["start", "stop"]


def test_runtime_smoke_probe_surfaces_background_startup_failure_before_cancel(
    tmp_path: Path,
) -> None:
    config = _certified_runtime_config(tmp_path)
    events: list[str] = []

    class Runtime:
        def __init__(self, cancellation: CancellationToken) -> None:
            self._cancellation = cancellation

        def start(self) -> None:
            events.append("start")
            self._cancellation.cancel()

        def wait(self) -> None:
            raise AssertionError("smoke probes do not call wait")

        def raise_if_failed(self) -> None:
            events.append("health")
            raise RuntimeError("exact background startup failure")

        def stop(self) -> None:
            events.append("stop")

    probe = RuntimeSmokeProbe(
        config,
        lambda _config, cancellation, _counters: Runtime(cancellation),
    )
    with pytest.raises(RuntimeError, match="exact background startup failure"):
        probe.start()
    probe.stop()
    assert events == ["start", "health", "stop"]


def test_stop_during_blocking_start_cancels_without_runtime_resurrection(
    tmp_path: Path,
) -> None:
    config = _certified_runtime_config(tmp_path)
    start_entered = Event()
    cancellation_seen = Event()
    release_start = Event()
    start_errors: list[BaseException] = []
    stop_errors: list[BaseException] = []
    events: list[str] = []

    class Runtime:
        def __init__(self, cancellation: CancellationToken) -> None:
            self._cancellation = cancellation

        def start(self) -> None:
            events.append("start")
            start_entered.set()
            assert self._cancellation.wait(2)
            cancellation_seen.set()
            assert release_start.wait(2)

        def wait(self) -> None:
            raise AssertionError("smoke probes do not call wait")

        def stop(self) -> None:
            events.append("stop")

    probe = RuntimeSmokeProbe(
        config,
        lambda _config, cancellation, _counters: Runtime(cancellation),
    )

    def start_probe() -> None:
        try:
            probe.start()
        except BaseException as error:
            start_errors.append(error)

    def stop_probe() -> None:
        try:
            probe.stop()
        except BaseException as error:
            stop_errors.append(error)

    start_thread = Thread(target=start_probe)
    stop_thread = Thread(target=stop_probe)
    start_thread.start()
    assert start_entered.wait(2)
    stop_thread.start()
    assert cancellation_seen.wait(2)

    with pytest.raises(RuntimeError, match="running runtime"):
        probe.snapshot()

    release_start.set()
    start_thread.join(2)
    stop_thread.join(2)
    assert not start_thread.is_alive()
    assert not stop_thread.is_alive()
    assert len(start_errors) == 1
    assert isinstance(start_errors[0], LifecycleCancelled)
    assert stop_errors == []
    assert events == ["start", "stop"]
    with pytest.raises(RuntimeError, match="running runtime"):
        probe.snapshot()


def test_concurrent_stops_invoke_runtime_stop_once(tmp_path: Path) -> None:
    config = _certified_runtime_config(tmp_path)
    stop_entered = Event()
    release_stop = Event()
    stop_errors: list[BaseException] = []
    stop_calls = 0

    class Runtime:
        def start(self) -> None:
            return

        def wait(self) -> None:
            raise AssertionError("smoke probes do not call wait")

        def stop(self) -> None:
            nonlocal stop_calls
            stop_calls += 1
            stop_entered.set()
            assert release_stop.wait(2)

    probe = RuntimeSmokeProbe(config, lambda *_args: Runtime())
    probe.start()

    def stop_probe() -> None:
        try:
            probe.stop()
        except BaseException as error:
            stop_errors.append(error)

    first = Thread(target=stop_probe)
    second = Thread(target=stop_probe)
    first.start()
    assert stop_entered.wait(2)
    second.start()
    with pytest.raises(RuntimeError, match="running runtime"):
        probe.snapshot()
    release_stop.set()
    first.join(2)
    second.join(2)
    assert not first.is_alive()
    assert not second.is_alive()
    assert stop_errors == []
    assert stop_calls == 1


def test_reentrant_stop_during_shutdown_fails_without_retry(tmp_path: Path) -> None:
    config = _certified_runtime_config(tmp_path)
    reentrant_errors: list[BaseException] = []
    stop_calls = 0
    probe: RuntimeSmokeProbe

    class Runtime:
        def start(self) -> None:
            return

        def wait(self) -> None:
            raise AssertionError("smoke probes do not call wait")

        def stop(self) -> None:
            nonlocal stop_calls
            stop_calls += 1
            try:
                probe.stop()
            except BaseException as error:
                reentrant_errors.append(error)

    probe = RuntimeSmokeProbe(config, lambda *_args: Runtime())
    probe.start()
    probe.stop()
    probe.stop()

    assert stop_calls == 1
    assert len(reentrant_errors) == 1
    assert isinstance(reentrant_errors[0], RuntimeError)
    assert "reentrantly during shutdown" in str(reentrant_errors[0])


def test_reentrant_stop_during_startup_fails_and_cleans_up_once(
    tmp_path: Path,
) -> None:
    config = _certified_runtime_config(tmp_path)
    stop_calls = 0
    probe: RuntimeSmokeProbe

    class Runtime:
        def start(self) -> None:
            probe.stop()

        def wait(self) -> None:
            raise AssertionError("smoke probes do not call wait")

        def stop(self) -> None:
            nonlocal stop_calls
            stop_calls += 1

    probe = RuntimeSmokeProbe(config, lambda *_args: Runtime())
    with pytest.raises(RuntimeError, match="reentrantly during startup"):
        probe.start()
    probe.stop()

    assert stop_calls == 1
    with pytest.raises(RuntimeError, match="running runtime"):
        probe.snapshot()


def test_failed_smoke_shutdown_retains_runtime_for_explicit_retry(
    tmp_path: Path,
) -> None:
    config = _certified_runtime_config(tmp_path)
    stop_calls = 0

    class Runtime:
        def start(self) -> None:
            return

        def wait(self) -> None:
            raise AssertionError("smoke probes do not call wait")

        def stop(self) -> None:
            nonlocal stop_calls
            stop_calls += 1
            if stop_calls == 1:
                raise RuntimeError("shutdown failed")

    probe = RuntimeSmokeProbe(config, lambda *_args: Runtime())
    probe.start()

    with pytest.raises(RuntimeError, match="shutdown failed"):
        probe.stop()
    with pytest.raises(RuntimeError, match="running runtime"):
        probe.snapshot()

    probe.stop()
    probe.stop()
    assert stop_calls == 2


def test_smoke_snapshot_checks_optional_runtime_health(tmp_path: Path) -> None:
    config = _certified_runtime_config(tmp_path)
    health_calls = 0

    class Runtime:
        def start(self) -> None:
            return

        def wait(self) -> None:
            raise AssertionError("smoke probes do not call wait")

        def raise_if_failed(self) -> None:
            nonlocal health_calls
            health_calls += 1
            raise RuntimeError("background graph failed")

        def stop(self) -> None:
            return

    probe = RuntimeSmokeProbe(config, lambda *_args: Runtime())
    probe.start()
    with pytest.raises(RuntimeError, match="background graph failed"):
        probe.snapshot()
    assert health_calls == 1
    probe.stop()


def test_failed_partial_start_cleanup_can_be_retried(tmp_path: Path) -> None:
    config = _certified_runtime_config(tmp_path)
    stop_calls = 0

    class Runtime:
        def start(self) -> None:
            raise RuntimeError("startup failed")

        def wait(self) -> None:
            raise AssertionError("smoke probes do not call wait")

        def stop(self) -> None:
            nonlocal stop_calls
            stop_calls += 1
            if stop_calls == 1:
                raise RuntimeError("startup cleanup failed")

    probe = RuntimeSmokeProbe(config, lambda *_args: Runtime())

    with pytest.raises(RuntimeError, match="startup cleanup failed"):
        probe.start()
    probe.stop()

    assert stop_calls == 2
