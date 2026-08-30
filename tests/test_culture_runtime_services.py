from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import subprocess
import threading
from typing import Any

import numpy as np
from pydantic import ValidationError
import pytest
import torch

from autodidact.actor import GOAL_TOKEN_DIM
from autodidact.culture.config import CultureModelSpec
from autodidact.culture.director import (
    ContinuousDirector,
    DirectorAlreadyRunningError,
    DirectorRevision,
    FrozenHashTextEncoder,
    OwnedPixelFrame,
)
from autodidact.culture.local_server import (
    CultureArtifactUnavailableError,
    CultureGpuUnavailableError,
    CultureServerOwnershipError,
    CultureServerStartupError,
    CultureServerStopError,
    LlamaCppArtifacts,
    LocalLlamaCppServer,
    QueriedGpu,
    resolve_local_llama_cpp_artifacts,
    select_queried_gpu_by_name,
)
from autodidact.culture.transport import CultureUnavailableError


def _spec() -> CultureModelSpec:
    return CultureModelSpec(
        backend="llama_cpp_openai_v1",
        model_id="owner/local-vlm-GGUF",
        revision="a" * 40,
        model_file="model-Q4.gguf",
        projector_file="mmproj-model-Q8.gguf",
        local_files_only=True,
        base_url="http://127.0.0.1:8090",
        request_timeout_seconds=120.0,
        max_attempts=3,
    )


def _artifacts(tmp_path: Path) -> LlamaCppArtifacts:
    tmp_path.mkdir(parents=True, exist_ok=True)
    executable = tmp_path / ("llama-server.exe" if os.name == "nt" else "llama-server")
    model = tmp_path / _spec().model_file
    projector = tmp_path / _spec().projector_file
    for path in (executable, model, projector):
        path.write_bytes(b"local fixture")
    return LlamaCppArtifacts(executable, model, projector)


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value

    def sleep(self, seconds: float) -> None:
        assert seconds >= 0.0
        self.value += seconds


class _Process:
    def __init__(self, pid: int = 4242) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.wait_timeouts: list[float | None] = []

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.wait_timeouts.append(timeout)
        if self.returncode is None:
            raise subprocess.TimeoutExpired("llama-server", timeout)
        return self.returncode


class _ProcessFactory:
    def __init__(self, process: _Process) -> None:
        self.process = process
        self.calls: list[tuple[tuple[str, ...], dict[str, Any]]] = []

    def __call__(self, arguments: tuple[str, ...], **kwargs: Any) -> _Process:
        self.calls.append((arguments, kwargs))
        return self.process


class _Health:
    def __init__(self, values: list[bool], *, default: bool = False) -> None:
        self.values = deque(values)
        self.default = default
        self.calls: list[tuple[str, float]] = []

    def __call__(self, url: str, timeout: float) -> bool:
        self.calls.append((url, timeout))
        return self.values.popleft() if self.values else self.default


def test_local_artifact_resolution_uses_exact_pinned_cache_without_fallback(
    tmp_path: Path,
) -> None:
    spec = _spec()
    executable = tmp_path / "tools" / "llama-server.exe"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"exe")
    cache = tmp_path / "cache"
    snapshot = cache / "models--owner--local-vlm-GGUF" / "snapshots" / spec.revision
    snapshot.mkdir(parents=True)
    model = snapshot / spec.model_file
    projector = snapshot / spec.projector_file
    model.write_bytes(b"model")
    projector.write_bytes(b"projector")

    resolved = resolve_local_llama_cpp_artifacts(
        spec,
        executable=executable,
        cache_roots=[cache],
        environment={},
        project_root=tmp_path,
    )

    assert resolved == LlamaCppArtifacts(
        executable.resolve(),
        model.resolve(),
        projector.resolve(),
    )
    projector.unlink()
    with pytest.raises(CultureArtifactUnavailableError, match="absent.*local cache"):
        resolve_local_llama_cpp_artifacts(
            spec,
            executable=executable,
            cache_roots=[cache],
            environment={},
            project_root=tmp_path,
        )


def test_gpu_selection_uses_only_queried_name_and_occurrence() -> None:
    inventory = (
        QueriedGpu("GPU-old", "NVIDIA GeForce RTX 2080 Ti"),
        QueriedGpu("GPU-learn", "NVIDIA GeForce RTX 4090"),
        QueriedGpu("GPU-culture", "NVIDIA GeForce RTX 4090"),
    )

    selected = select_queried_gpu_by_name(
        inventory,
        "RTX 4090",
        occurrence=1,
    )

    assert selected.uuid == "GPU-culture"
    with pytest.raises(CultureGpuUnavailableError, match="occurrence 2"):
        select_queried_gpu_by_name(inventory, "RTX 4090", occurrence=2)
    with pytest.raises(TypeError, match="occurrence"):
        select_queried_gpu_by_name(inventory, "RTX 4090", occurrence=True)


def test_owned_llama_server_launches_hidden_with_jinja_logs_and_exact_gpu(
    tmp_path: Path,
) -> None:
    process = _Process()
    factory = _ProcessFactory(process)
    health = _Health([False, False, True])
    clock = _Clock()
    terminations: list[tuple[int, bool]] = []

    def terminate(pid: int, force: bool) -> None:
        terminations.append((pid, force))
        process.returncode = -9 if force else -15

    server = LocalLlamaCppServer(
        _spec(),
        artifacts=_artifacts(tmp_path),
        gpu_name="RTX 4090",
        gpu_occurrence=1,
        log_directory=tmp_path / "logs",
        startup_timeout_seconds=2.0,
        health_poll_seconds=0.5,
        stop_timeout_seconds=0.25,
        gpu_inventory=lambda: (
            QueriedGpu("GPU-learn", "NVIDIA GeForce RTX 4090"),
            QueriedGpu("GPU-culture", "NVIDIA GeForce RTX 4090"),
        ),
        health_probe=health,
        process_factory=factory,
        terminate_tree=terminate,
        environment={"PATH": "local-only"},
        clock=clock,
        sleeper=clock.sleep,
    )

    server.start()

    assert server.running
    assert server.process_id == process.pid
    assert len(factory.calls) == 1
    arguments, kwargs = factory.calls[0]
    assert arguments[-1] == "--jinja"
    assert arguments[arguments.index("-m") + 1].endswith(_spec().model_file)
    assert arguments[arguments.index("--mmproj") + 1].endswith(_spec().projector_file)
    assert kwargs["shell"] is False
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-culture"
    assert not any("pci" in item.casefold() for item in arguments)
    if os.name == "nt":
        assert kwargs["creationflags"] & subprocess.CREATE_NO_WINDOW
        assert kwargs["startupinfo"].wShowWindow == subprocess.SW_HIDE
    assert server.paths.stdout_log.is_file()
    assert server.paths.stderr_log.is_file()
    launch = json.loads(server.paths.launch_log.read_text(encoding="utf-8"))
    assert launch["pid"] == process.pid
    assert launch["gpu"] == {
        "name": "NVIDIA GeForce RTX 4090",
        "uuid": "GPU-culture",
    }
    assert launch["arguments"][-1] == "--jinja"

    with pytest.raises(CultureServerOwnershipError, match="already has an owner"):
        server.start()
    server.stop()
    server.stop()

    assert terminations == [(process.pid, False)]
    assert not server.running
    assert kwargs["stdout"].closed
    assert kwargs["stderr"].closed


def test_server_refuses_unowned_endpoint_and_timeout_kills_only_spawned_pid(
    tmp_path: Path,
) -> None:
    external_factory = _ProcessFactory(_Process(1001))
    external_terminations: list[tuple[int, bool]] = []
    external = LocalLlamaCppServer(
        _spec(),
        artifacts=_artifacts(tmp_path / "external"),
        gpu_name="4090",
        gpu_occurrence=0,
        log_directory=tmp_path / "external-logs",
        gpu_inventory=lambda: (QueriedGpu("GPU-one", "RTX 4090"),),
        health_probe=_Health([True]),
        process_factory=external_factory,
        terminate_tree=lambda pid, force: external_terminations.append((pid, force)),
        environment={},
    )
    with pytest.raises(CultureServerOwnershipError, match="healthy and unowned"):
        external.start()
    assert external_factory.calls == []
    assert external_terminations == []

    process = _Process(2002)
    factory = _ProcessFactory(process)
    clock = _Clock()
    terminations: list[tuple[int, bool]] = []

    def terminate(pid: int, force: bool) -> None:
        terminations.append((pid, force))
        process.returncode = -15

    timed_out = LocalLlamaCppServer(
        _spec(),
        artifacts=_artifacts(tmp_path / "timeout"),
        gpu_name="4090",
        gpu_occurrence=0,
        log_directory=tmp_path / "timeout-logs",
        startup_timeout_seconds=1.0,
        health_poll_seconds=0.4,
        gpu_inventory=lambda: (QueriedGpu("GPU-one", "RTX 4090"),),
        health_probe=_Health([False], default=False),
        process_factory=factory,
        terminate_tree=terminate,
        environment={},
        clock=clock,
        sleeper=clock.sleep,
    )
    with pytest.raises(CultureServerStartupError, match="did not become healthy"):
        timed_out.start()
    assert terminations == [(process.pid, False)]
    assert timed_out.process_id is None


def test_server_force_fallback_and_failed_stop_retain_exact_ownership(
    tmp_path: Path,
) -> None:
    process = _Process(3003)
    factory = _ProcessFactory(process)
    calls: list[tuple[int, bool]] = []

    def force_required(pid: int, force: bool) -> None:
        calls.append((pid, force))
        if not force:
            raise CultureServerStopError("process can only be terminated forcefully")
        process.returncode = -9

    server = LocalLlamaCppServer(
        _spec(),
        artifacts=_artifacts(tmp_path / "force"),
        gpu_name="4090",
        gpu_occurrence=0,
        log_directory=tmp_path / "force-logs",
        gpu_inventory=lambda: (QueriedGpu("GPU-one", "RTX 4090"),),
        health_probe=_Health([False, True]),
        process_factory=factory,
        terminate_tree=force_required,
        environment={},
    )
    server.start()
    server.stop()
    assert calls == [(process.pid, False), (process.pid, True)]
    assert server.process_id is None

    retained_process = _Process(4004)
    retained_factory = _ProcessFactory(retained_process)
    retained_calls: list[tuple[int, bool]] = []
    allow_stop = False

    def initially_broken(pid: int, force: bool) -> None:
        nonlocal allow_stop
        retained_calls.append((pid, force))
        if not allow_stop:
            raise CultureServerStopError("tree terminator unavailable")
        retained_process.returncode = -9 if force else -15

    retained = LocalLlamaCppServer(
        _spec(),
        artifacts=_artifacts(tmp_path / "retained"),
        gpu_name="4090",
        gpu_occurrence=0,
        log_directory=tmp_path / "retained-logs",
        gpu_inventory=lambda: (QueriedGpu("GPU-one", "RTX 4090"),),
        health_probe=_Health([False, True]),
        process_factory=retained_factory,
        terminate_tree=initially_broken,
        environment={},
    )
    retained.start()
    stdout_stream = retained_factory.calls[0][1]["stdout"]
    with pytest.raises(CultureServerStopError, match="ownership retained"):
        retained.stop()
    assert retained.process_id == retained_process.pid
    assert retained.running
    assert not stdout_stream.closed
    assert retained_calls == [
        (retained_process.pid, False),
        (retained_process.pid, True),
    ]

    allow_stop = True
    retained.stop()
    assert retained.process_id is None
    assert stdout_stream.closed


def _revision(
    goal_text: str = "Move toward the newly visible doorway.",
    *,
    salience: float = 0.75,
    intrinsic_gate: bool = True,
) -> DirectorRevision:
    return DirectorRevision(
        goal_text=goal_text,
        egocentric_params=(0.0,) * 16,
        style=(0.25,) * 8,
        salience=salience,
        intrinsic_gate=intrinsic_gate,
    )


def _wire_revision(
    goal_text: str = "Move toward the newly visible doorway.",
    *,
    salience_level: int = 3,
    intrinsic_gate: bool = True,
) -> dict[str, object]:
    return {
        "g": goal_text,
        "a": salience_level,
        "i": intrinsic_gate,
    }


class _DirectorClient:
    def __init__(self, responses: list[dict[str, object] | Exception]) -> None:
        self.responses = deque(responses)
        self.calls: list[dict[str, Any]] = []
        self.called = threading.Event()

    def complete_model_with_budget(
        self,
        images: list[np.ndarray],
        prompt: str,
        response_model: type[Any],
        *,
        time_budget_seconds: float,
        max_tokens: int | None = None,
    ) -> Any:
        self.calls.append(
            {
                "images": images,
                "prompt": prompt,
                "response_model": response_model,
                "budget": time_budget_seconds,
                "max_tokens": max_tokens,
            }
        )
        self.called.set()
        response = self.responses.popleft()
        if isinstance(response, Exception):
            raise response
        return response_model.model_validate(response)


def test_director_publishes_atomic_344_goal_token_and_intrinsic_gate() -> None:
    source = np.full((12, 16, 3), 17, dtype=np.uint8)
    owned = OwnedPixelFrame("collector:0", 7, source)
    source[:] = 99
    client = _DirectorClient([_wire_revision(intrinsic_gate=False)])
    clock = _Clock()
    director = ContinuousDirector(
        client,
        lambda: owned,
        frame_owner_id="collector:0",
        clock=clock,
    )

    assert director.revise_once()
    latest = director.latest()

    assert latest.revision == 1
    assert latest.frame_sequence == 7
    assert latest.goal_token.tensor().shape == (GOAL_TOKEN_DIM,)
    assert latest.goal_token.tensor().dtype == torch.float32
    assert latest.salience == pytest.approx(0.75)
    assert latest.intrinsic_salience == 0.0
    assert torch.count_nonzero(latest.goal_token.egocentric_params) > 0
    assert torch.count_nonzero(latest.goal_token.style) > 0
    assert bool((latest.goal_token.egocentric_params.abs() <= 1.0).all().item())
    assert bool((latest.goal_token.style.abs() <= 1.0).all().item())
    assert np.all(client.calls[0]["images"][0] == 17)
    wire_schema = client.calls[0]["response_model"].model_json_schema()
    assert set(wire_schema["properties"]) == {"g", "a", "i"}
    assert client.calls[0]["budget"] == pytest.approx(1.75)
    assert client.calls[0]["max_tokens"] == 48
    assert "current standing goal" in client.calls[0]["prompt"]

    repeated = ContinuousDirector(
        _DirectorClient([_wire_revision(intrinsic_gate=False)]),
        lambda: owned,
        frame_owner_id="collector:0",
        clock=_Clock(),
    )
    assert repeated.revise_once()
    repeated_token = repeated.latest().goal_token
    assert torch.equal(
        latest.goal_token.egocentric_params,
        repeated_token.egocentric_params,
    )
    assert torch.equal(latest.goal_token.style, repeated_token.style)

    latest.goal_token.text_embedding[0] = 999.0
    assert director.latest().goal_token.text_embedding[0].item() != 999.0
    assert torch.equal(
        FrozenHashTextEncoder(256, namespace="stable").encode("Same goal"),
        FrozenHashTextEncoder(256, namespace="stable").encode("Same goal"),
    )


def test_director_keeps_standing_modulation_through_outage_and_foreign_frame() -> None:
    frame = OwnedPixelFrame(
        "collector:0",
        1,
        np.zeros((4, 5, 3), dtype=np.uint8),
    )
    client = _DirectorClient([CultureUnavailableError("server down")])
    director = ContinuousDirector(
        client,
        lambda: frame,
        frame_owner_id="collector:0",
    )
    before = director.latest()

    assert not director.revise_once()
    after = director.latest()

    assert after.revision == before.revision == 0
    assert after.goal_text == before.goal_text
    assert torch.equal(after.goal_token.tensor(), before.goal_token.tensor())
    status = director.status()
    assert status.failed_revisions == 1
    assert "server down" in (status.last_error or "")

    foreign_client = _DirectorClient([_wire_revision()])
    foreign = ContinuousDirector(
        foreign_client,
        lambda: OwnedPixelFrame("other", 2, frame.frame_u8),
        frame_owner_id="collector:0",
    )
    assert not foreign.revise_once()
    assert foreign_client.calls == []
    assert "foreign-owned" in (foreign.status().last_error or "")

    timeout = ContinuousDirector(
        _DirectorClient(
            [CultureUnavailableError("culture model call exhausted its time budget")]
        ),
        lambda: frame,
        frame_owner_id="collector:0",
    )
    timeout_before = timeout.latest()
    assert not timeout.revise_once()
    timeout_after = timeout.latest()
    assert timeout_after.revision == timeout_before.revision == 0
    assert torch.equal(
        timeout_after.goal_token.tensor(),
        timeout_before.goal_token.tensor(),
    )
    assert "time budget" in (timeout.status().last_error or "")


def test_director_background_cadence_and_clean_stop_are_nonblocking() -> None:
    frame = OwnedPixelFrame(
        "collector:0",
        3,
        np.zeros((4, 5, 3), dtype=np.uint8),
    )
    client = _DirectorClient([_wire_revision()])
    waits: list[float] = []

    def waiter(stop_event: threading.Event, delay: float) -> bool:
        waits.append(delay)
        stop_event.set()
        return True

    director = ContinuousDirector(
        client,
        lambda: frame,
        frame_owner_id="collector:0",
        revision_interval_seconds=0.5,
        waiter=waiter,
    )
    director.start()
    assert client.called.wait(1.0)
    with pytest.raises(DirectorAlreadyRunningError):
        director.start()
    director.stop(timeout_seconds=2.5)

    assert director.latest().revision == 1
    assert not director.status().running
    assert len(waits) == 1
    assert 0.0 <= waits[0] <= 0.5
    director.stop()


def test_director_schema_and_cadence_boundaries_fail_closed() -> None:
    with pytest.raises(ValidationError):
        DirectorRevision.model_validate(
            {
                **_revision().model_dump(mode="python"),
                "style": [0.0] * 7,
            }
        )
    with pytest.raises(ValidationError):
        DirectorRevision.model_validate(
            {
                **_revision().model_dump(mode="python"),
                "unexpected": "forbidden",
            }
        )
    frame = OwnedPixelFrame(
        "collector:0",
        0,
        np.zeros((2, 2, 3), dtype=np.uint8),
    )
    client = _DirectorClient([_wire_revision()])
    for invalid in (0.49, 2.01):
        with pytest.raises(ValueError, match="0.5-2.0 cadence"):
            ContinuousDirector(
                client,
                lambda: frame,
                frame_owner_id="collector:0",
                revision_interval_seconds=invalid,
            )

    with pytest.raises(ValueError, match=r"\[1, 48\]"):
        ContinuousDirector(
            client,
            lambda: frame,
            frame_owner_id="collector:0",
            max_tokens=49,
        )

    invalid_wire = ContinuousDirector(
        _DirectorClient(
            [
                {
                    **_wire_revision(),
                    "unexpected": "forbidden",
                }
            ]
        ),
        lambda: frame,
        frame_owner_id="collector:0",
    )
    assert not invalid_wire.revise_once()
    assert invalid_wire.latest().revision == 0
    assert invalid_wire.status().failed_revisions == 1
