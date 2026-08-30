"""Owned local llama.cpp server lifecycle for the culture model seat."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from types import MappingProxyType
from typing import IO, Protocol
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .config import CultureModelSpec


class CultureServerError(RuntimeError):
    """Base error for local culture-server ownership and launch failures."""


class CultureArtifactUnavailableError(CultureServerError):
    """A pinned local executable or model artifact is absent."""


class CultureGpuUnavailableError(CultureServerError):
    """No queried GPU name satisfies the requested occurrence."""


class CultureServerOwnershipError(CultureServerError):
    """The configured endpoint is already served by an unowned process."""


class CultureServerStartupError(CultureServerError):
    """The spawned process exited or failed to become healthy."""


class CultureServerStopError(CultureServerError):
    """The exact spawned process tree could not be stopped."""


@dataclass(frozen=True, slots=True)
class LlamaCppArtifacts:
    executable: Path
    model: Path
    projector: Path


@dataclass(frozen=True, slots=True)
class QueriedGpu:
    uuid: str
    name: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.uuid, str)
            or not self.uuid.strip()
            or self.uuid != self.uuid.strip()
        ):
            raise ValueError("GPU uuid must be a nonblank trimmed string")
        if (
            not isinstance(self.name, str)
            or not self.name.strip()
            or self.name != self.name.strip()
        ):
            raise ValueError("GPU name must be a nonblank trimmed string")


@dataclass(frozen=True, slots=True)
class LlamaCppLaunchOptions:
    context_size: int = 16_384
    parallel_slots: int = 1
    gpu_layers: int = 99
    image_max_tokens: int = 1_120

    def __post_init__(self) -> None:
        for name in (
            "context_size",
            "parallel_slots",
            "gpu_layers",
            "image_max_tokens",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class CultureServerPaths:
    stdout_log: Path
    stderr_log: Path
    launch_log: Path


class OwnedProcess(Protocol):
    pid: int
    returncode: int | None

    def poll(self) -> int | None: ...

    def wait(self, timeout: float | None = None) -> int: ...


ProcessFactory = Callable[..., OwnedProcess]
HealthProbe = Callable[[str, float], bool]
GpuInventoryProvider = Callable[[], tuple[QueriedGpu, ...]]
ProcessTreeTerminator = Callable[[int, bool], None]


def _project_root() -> Path:
    module_path = Path(__file__).resolve()
    for parent in module_path.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return module_path.parents[3]


def _default_huggingface_cache_roots(
    environment: Mapping[str, str],
) -> tuple[Path, ...]:
    candidates: list[Path] = []
    for variable in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        value = environment.get(variable)
        if value:
            candidates.append(Path(value).expanduser())
    hf_home = environment.get("HF_HOME")
    if hf_home:
        candidates.append(Path(hf_home).expanduser() / "hub")
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")
    unique: list[Path] = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in unique:
            unique.append(resolved)
    return tuple(unique)


def _required_file(path: Path, label: str) -> Path:
    try:
        resolved = path.expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise CultureArtifactUnavailableError(
            f"required local {label} does not exist: {path}"
        ) from error
    if not resolved.is_file():
        raise CultureArtifactUnavailableError(
            f"required local {label} is not a file: {resolved}"
        )
    return resolved


def _resolve_executable(
    *,
    explicit: str | os.PathLike[str] | None,
    environment: Mapping[str, str],
    project_root: Path,
) -> Path:
    if explicit is not None:
        return _required_file(Path(explicit), "llama-server executable")
    configured = environment.get("AUTODIDACT_LLAMA_SERVER")
    if configured:
        return _required_file(Path(configured), "llama-server executable")

    executable_names = (
        ("llama-server.exe", "llama-server")
        if os.name == "nt"
        else ("llama-server", "llama-server.exe")
    )
    candidates = [
        *(project_root / "tools" / "llamacpp" / name for name in executable_names),
        *(Path.home() / "tools" / "llamacpp" / name for name in executable_names),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve(strict=True)
    for name in executable_names:
        located = shutil.which(name)
        if located is not None:
            return _required_file(Path(located), "llama-server executable")
    raise CultureArtifactUnavailableError(
        "no local llama-server executable was found; set "
        "AUTODIDACT_LLAMA_SERVER to an existing file"
    )


def resolve_local_llama_cpp_artifacts(
    spec: CultureModelSpec,
    *,
    executable: str | os.PathLike[str] | None = None,
    cache_roots: Sequence[str | os.PathLike[str]] | None = None,
    environment: Mapping[str, str] | None = None,
    project_root: str | os.PathLike[str] | None = None,
) -> LlamaCppArtifacts:
    """Resolve only exact pinned local files; this function never downloads."""

    if not isinstance(spec, CultureModelSpec):
        raise TypeError("spec must be a CultureModelSpec")
    if spec.local_files_only is not True:
        raise CultureArtifactUnavailableError(
            "culture artifact resolution requires local_files_only=true"
        )
    selected_environment = os.environ if environment is None else environment
    if not isinstance(selected_environment, Mapping):
        raise TypeError("environment must be a string mapping")
    root = (
        _project_root()
        if project_root is None
        else Path(project_root).expanduser().resolve()
    )
    server = _resolve_executable(
        explicit=executable,
        environment=selected_environment,
        project_root=root,
    )
    selected_cache_roots = (
        _default_huggingface_cache_roots(selected_environment)
        if cache_roots is None
        else tuple(Path(item).expanduser().resolve() for item in cache_roots)
    )
    if not selected_cache_roots:
        raise CultureArtifactUnavailableError(
            "at least one local Hugging Face cache root is required"
        )
    repository = "models--" + spec.model_id.replace("/", "--")
    checked_snapshots: list[Path] = []
    for cache_root in selected_cache_roots:
        snapshot = cache_root / repository / "snapshots" / spec.revision
        checked_snapshots.append(snapshot)
        model = snapshot / spec.model_file
        projector = snapshot / spec.projector_file
        if model.is_file() and projector.is_file():
            return LlamaCppArtifacts(
                executable=server,
                model=_required_file(model, "culture GGUF model"),
                projector=_required_file(projector, "culture GGUF projector"),
            )
    rendered = ", ".join(str(path) for path in checked_snapshots)
    raise CultureArtifactUnavailableError(
        "pinned culture GGUF model/projector are absent from local cache "
        f"snapshot(s): {rendered}"
    )


def query_nvidia_gpus_by_name() -> tuple[QueriedGpu, ...]:
    """Query UUID and advertised name without consulting PCI or ordinals."""

    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise CultureGpuUnavailableError(
            "cannot query local NVIDIA GPU names"
        ) from error
    rows: list[QueriedGpu] = []
    try:
        for fields in csv.reader(completed.stdout.splitlines()):
            if not fields or all(not value.strip() for value in fields):
                continue
            if len(fields) != 2:
                raise ValueError("GPU query row must have UUID and name")
            rows.append(QueriedGpu(uuid=fields[0].strip(), name=fields[1].strip()))
    except (csv.Error, ValueError) as error:
        raise CultureGpuUnavailableError(
            "nvidia-smi returned an invalid UUID/name inventory"
        ) from error
    if not rows:
        raise CultureGpuUnavailableError("nvidia-smi returned no GPUs")
    return tuple(rows)


def select_queried_gpu_by_name(
    inventory: Sequence[QueriedGpu],
    name: str,
    *,
    occurrence: int,
) -> QueriedGpu:
    """Select the requested occurrence using queried names and nothing else."""

    _validate_gpu_selector(name, occurrence)
    if not isinstance(inventory, Sequence) or any(
        type(item) is not QueriedGpu for item in inventory
    ):
        raise TypeError("inventory must contain QueriedGpu values")
    wanted = name.casefold()
    matching = tuple(item for item in inventory if wanted in item.name.casefold())
    if occurrence >= len(matching):
        visible = tuple(item.name for item in inventory)
        raise CultureGpuUnavailableError(
            f"no occurrence {occurrence} of queried GPU name containing "
            f"{name!r}; visible names: {visible!r}"
        )
    return matching[occurrence]


def _validate_gpu_selector(name: object, occurrence: object) -> None:
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ValueError("GPU name must be a nonblank trimmed string")
    if isinstance(occurrence, bool) or not isinstance(occurrence, int):
        raise TypeError("GPU occurrence must be a nonnegative integer")
    if occurrence < 0:
        raise ValueError("GPU occurrence must be a nonnegative integer")


def _health_probe(url: str, timeout_seconds: float) -> bool:
    try:
        request = Request(url, method="GET", headers={"Accept": "application/json"})
        with urlopen(request, timeout=timeout_seconds) as response:
            if response.getcode() != 200:
                return False
            body = response.read(65_537)
    except Exception:
        return False
    if not isinstance(body, bytes) or len(body) > 65_536:
        return False
    try:
        payload = json.loads(body)
    except (UnicodeError, json.JSONDecodeError):
        return False
    return isinstance(payload, dict) and payload.get("status") == "ok"


def _terminate_owned_process_tree(pid: int, force: bool) -> None:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        raise ValueError("owned process pid must be a positive integer")
    if type(force) is not bool:
        raise TypeError("force must be a bool")
    if os.name == "nt":
        command = ["taskkill", "/PID", str(pid), "/T"]
        if force:
            command.append("/F")
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise CultureServerStopError(
                f"taskkill could not stop owned process tree {pid}: {detail}"
            )
        return
    try:
        process_group = os.getpgid(pid)
    except ProcessLookupError:
        return
    if process_group != pid:
        raise CultureServerStopError(
            "refusing to signal a process group not owned by the spawned session"
        )
    os.killpg(process_group, signal.SIGKILL if force else signal.SIGTERM)


def _clock_read(clock: Callable[[], float]) -> float:
    value = clock()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CultureServerError("server clock must return a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise CultureServerError("server clock must return a finite number")
    return result


def _append_launch_record(
    path: Path,
    *,
    process: OwnedProcess,
    gpu: QueriedGpu,
    artifacts: LlamaCppArtifacts,
    arguments: Sequence[str],
) -> None:
    record = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "pid": process.pid,
        "gpu": {"uuid": gpu.uuid, "name": gpu.name},
        "executable": str(artifacts.executable),
        "model": str(artifacts.model),
        "projector": str(artifacts.projector),
        "arguments": list(arguments[1:]),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, sort_keys=True, separators=(",", ":")))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


class LocalLlamaCppServer:
    """Spawn, health-check, and exclusively own one local llama.cpp process."""

    def __init__(
        self,
        spec: CultureModelSpec,
        *,
        artifacts: LlamaCppArtifacts,
        gpu_name: str,
        gpu_occurrence: int,
        log_directory: str | os.PathLike[str],
        options: LlamaCppLaunchOptions = LlamaCppLaunchOptions(),
        startup_timeout_seconds: float = 120.0,
        health_poll_seconds: float = 0.5,
        stop_timeout_seconds: float = 10.0,
        gpu_inventory: GpuInventoryProvider = query_nvidia_gpus_by_name,
        health_probe: HealthProbe = _health_probe,
        process_factory: ProcessFactory = subprocess.Popen,
        terminate_tree: ProcessTreeTerminator = _terminate_owned_process_tree,
        environment: Mapping[str, str] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(spec, CultureModelSpec):
            raise TypeError("spec must be a CultureModelSpec")
        if not isinstance(artifacts, LlamaCppArtifacts):
            raise TypeError("artifacts must be LlamaCppArtifacts")
        if not isinstance(options, LlamaCppLaunchOptions):
            raise TypeError("options must be LlamaCppLaunchOptions")
        if not callable(gpu_inventory) or not callable(health_probe):
            raise TypeError("GPU inventory and health probe must be callable")
        if not callable(process_factory) or not callable(terminate_tree):
            raise TypeError("process factory and tree terminator must be callable")
        if not callable(clock) or not callable(sleeper):
            raise TypeError("clock and sleeper must be callable")
        self._startup_timeout = _positive_seconds(
            startup_timeout_seconds, "startup_timeout_seconds"
        )
        self._health_poll = _positive_seconds(
            health_poll_seconds, "health_poll_seconds"
        )
        self._stop_timeout = _positive_seconds(
            stop_timeout_seconds, "stop_timeout_seconds"
        )
        self._spec = spec
        self._artifacts = LlamaCppArtifacts(
            executable=_required_file(artifacts.executable, "llama-server executable"),
            model=_required_file(artifacts.model, "culture GGUF model"),
            projector=_required_file(artifacts.projector, "culture GGUF projector"),
        )
        if self._artifacts.model.name != spec.model_file:
            raise CultureArtifactUnavailableError(
                "culture model artifact does not match the configured model_file"
            )
        if self._artifacts.projector.name != spec.projector_file:
            raise CultureArtifactUnavailableError(
                "culture projector artifact does not match projector_file"
            )
        self._gpu_name = gpu_name
        self._gpu_occurrence = gpu_occurrence
        # Validate placement inputs before any process can be created.
        _validate_gpu_selector(gpu_name, gpu_occurrence)
        self._options = options
        log_root = Path(log_directory).expanduser().resolve()
        log_root.mkdir(parents=True, exist_ok=True)
        self.paths = CultureServerPaths(
            stdout_log=log_root / "llama-server.stdout.log",
            stderr_log=log_root / "llama-server.stderr.log",
            launch_log=log_root / "llama-server.launch.jsonl",
        )
        self._gpu_inventory = gpu_inventory
        self._health_probe = health_probe
        self._process_factory = process_factory
        self._terminate_tree = terminate_tree
        selected_environment = dict(os.environ if environment is None else environment)
        if any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in selected_environment.items()
        ):
            raise TypeError("environment must contain only string keys and values")
        self._environment = MappingProxyType(selected_environment)
        self._clock = clock
        self._sleeper = sleeper
        self._process: OwnedProcess | None = None
        self._stdout_stream: IO[bytes] | None = None
        self._stderr_stream: IO[bytes] | None = None

    @property
    def process_id(self) -> int | None:
        return None if self._process is None else self._process.pid

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self) -> None:
        if self._process is not None:
            raise CultureServerOwnershipError("culture server already has an owner")
        health_url = f"{self._spec.base_url}/health"
        if self._health_probe(health_url, min(self._health_poll, 1.0)):
            raise CultureServerOwnershipError(
                "configured culture endpoint is already healthy and unowned"
            )
        gpu = select_queried_gpu_by_name(
            self._gpu_inventory(),
            self._gpu_name,
            occurrence=self._gpu_occurrence,
        )
        arguments = self._arguments()
        child_environment = dict(self._environment)
        child_environment["CUDA_VISIBLE_DEVICES"] = gpu.uuid
        self._stdout_stream = self.paths.stdout_log.open("ab", buffering=0)
        self._stderr_stream = self.paths.stderr_log.open("ab", buffering=0)
        process_kwargs: dict[str, object] = {
            "cwd": str(self.paths.stdout_log.parent),
            "env": child_environment,
            "stdin": subprocess.DEVNULL,
            "stdout": self._stdout_stream,
            "stderr": self._stderr_stream,
            "shell": False,
        }
        if os.name == "nt":
            startup_info = subprocess.STARTUPINFO()
            startup_info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startup_info.wShowWindow = subprocess.SW_HIDE
            process_kwargs["startupinfo"] = startup_info
            process_kwargs["creationflags"] = (
                subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
            )
        else:
            process_kwargs["start_new_session"] = True
        try:
            process = self._process_factory(arguments, **process_kwargs)
        except BaseException:
            self._close_logs()
            raise
        if (
            isinstance(process.pid, bool)
            or not isinstance(process.pid, int)
            or process.pid <= 0
        ):
            self._close_logs()
            raise CultureServerStartupError(
                "process factory returned an invalid owned process pid"
            )
        self._process = process
        _append_launch_record(
            self.paths.launch_log,
            process=process,
            gpu=gpu,
            artifacts=self._artifacts,
            arguments=arguments,
        )
        started = _clock_read(self._clock)
        try:
            while True:
                return_code = process.poll()
                if return_code is not None:
                    raise CultureServerStartupError(
                        "spawned culture server exited before health check "
                        f"with code {return_code}; inspect {self.paths.stderr_log}"
                    )
                if self._health_probe(health_url, min(self._health_poll, 1.0)):
                    if process.poll() is not None:
                        raise CultureServerStartupError(
                            "spawned culture server exited during health check"
                        )
                    return
                now = _clock_read(self._clock)
                if now < started:
                    raise CultureServerStartupError("server clock moved backwards")
                remaining = self._startup_timeout - (now - started)
                if remaining <= 0.0:
                    raise CultureServerStartupError(
                        "spawned culture server did not become healthy within "
                        f"{self._startup_timeout:g} seconds; inspect "
                        f"{self.paths.stderr_log}"
                    )
                self._sleeper(min(self._health_poll, remaining))
        except BaseException as startup_error:
            try:
                self.stop()
            except CultureServerStopError as stop_error:
                raise CultureServerStopError(
                    "culture startup failed and its owned process tree did not stop"
                ) from stop_error
            raise startup_error

    def stop(self) -> None:
        process = self._process
        if process is None:
            self._close_logs()
            return
        if process.poll() is None:
            graceful_error: BaseException | None = None
            try:
                self._terminate_tree(process.pid, False)
            except BaseException as error:
                # Windows taskkill can explicitly require /F. Ownership is
                # retained and the exact same PID tree is force-targeted below.
                graceful_error = error
            if process.poll() is None and graceful_error is None:
                try:
                    process.wait(timeout=self._stop_timeout)
                except subprocess.TimeoutExpired as error:
                    graceful_error = error
                except BaseException as error:
                    graceful_error = error
            if process.poll() is None:
                force_error: BaseException | None = None
                try:
                    self._terminate_tree(process.pid, True)
                except BaseException as error:
                    force_error = error
                if process.poll() is None and force_error is None:
                    try:
                        process.wait(timeout=self._stop_timeout)
                    except subprocess.TimeoutExpired as error:
                        force_error = error
                    except BaseException as error:
                        force_error = error
                if process.poll() is None:
                    # Do not discard the only ownership handle or close the
                    # child's logs. A later stop call must target this exact PID.
                    cause = force_error or graceful_error
                    raise CultureServerStopError(
                        f"owned culture process tree {process.pid} did not stop; "
                        "ownership retained for retry"
                    ) from cause
        if process.poll() is None:
            raise CultureServerStopError(
                f"owned culture process tree {process.pid} is still running; "
                "ownership retained for retry"
            )
        self._process = None
        self._close_logs()

    def _arguments(self) -> tuple[str, ...]:
        parsed = urlsplit(self._spec.base_url)
        assert parsed.hostname is not None and parsed.port is not None
        return (
            str(self._artifacts.executable),
            "-m",
            str(self._artifacts.model),
            "--mmproj",
            str(self._artifacts.projector),
            "--host",
            parsed.hostname,
            "--port",
            str(parsed.port),
            "-ngl",
            str(self._options.gpu_layers),
            "-np",
            str(self._options.parallel_slots),
            "-c",
            str(self._options.context_size),
            "--image-max-tokens",
            str(self._options.image_max_tokens),
            "--jinja",
        )

    def _close_logs(self) -> None:
        for attribute in ("_stdout_stream", "_stderr_stream"):
            stream = getattr(self, attribute)
            if stream is not None:
                try:
                    stream.close()
                finally:
                    setattr(self, attribute, None)

    def __enter__(self) -> "LocalLlamaCppServer":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


def _positive_seconds(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite positive number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return result


__all__ = [
    "CultureArtifactUnavailableError",
    "CultureGpuUnavailableError",
    "CultureServerError",
    "CultureServerOwnershipError",
    "CultureServerPaths",
    "CultureServerStartupError",
    "CultureServerStopError",
    "LlamaCppArtifacts",
    "LlamaCppLaunchOptions",
    "LocalLlamaCppServer",
    "QueriedGpu",
    "query_nvidia_gpus_by_name",
    "resolve_local_llama_cpp_artifacts",
    "select_queried_gpu_by_name",
]
