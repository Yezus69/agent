"""Validate an AUTODIDACT run config and start an explicitly supplied runtime."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import importlib
import os
from pathlib import Path
import signal
from threading import RLock
from typing import Mapping, Protocol, runtime_checkable

from .boot import UncertifiedBootRecordError
from .config import RuntimeConfig, load_runtime_config
from .lifecycle import CancellationToken, LifecycleCancelled, RuntimeCounters


class RuntimeFactoryUnavailableError(RuntimeError):
    """No real collection/learner runtime has been selected."""


@runtime_checkable
class RuntimeHandle(Protocol):
    def start(self) -> object: ...

    def wait(self) -> object: ...

    def stop(self) -> object: ...


RuntimeFactory = Callable[
    [RuntimeConfig, CancellationToken, RuntimeCounters],
    RuntimeHandle,
]

_DEFAULT_RUNTIME_CONFIG = (
    Path(__file__).resolve().parents[3] / "configs" / "runs" / "sm64_m1.yaml"
)
_RUNTIME_CONFIG_ENV = "AUTODIDACT_RUNTIME_CONFIG"
_WINDOWS_BREAK_SIGNAL = getattr(signal, "SIGBREAK", None) if os.name == "nt" else None


def _reset_windows_ctrl_c_ignore() -> bool:
    import ctypes

    return bool(ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False))


_WINDOWS_CTRL_C_RESET: Callable[[], bool] | None = (
    _reset_windows_ctrl_c_ignore if os.name == "nt" else None
)


def _install_platform_interrupt_handler() -> None:
    """Make Windows console events follow the normal cleanup path."""

    reset_ctrl_c = _WINDOWS_CTRL_C_RESET
    if reset_ctrl_c is None:
        return
    if not reset_ctrl_c():
        raise OSError("failed to restore Windows Ctrl-C handling")
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if _WINDOWS_BREAK_SIGNAL is not None:
        signal.signal(_WINDOWS_BREAK_SIGNAL, signal.default_int_handler)


def _load_factory(reference: str) -> RuntimeFactory:
    module_name, separator, attribute = reference.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("runtime factory must use module:attribute syntax")
    module = importlib.import_module(module_name)
    factory = getattr(module, attribute)
    if not callable(factory):
        raise TypeError(f"runtime factory is not callable: {reference}")
    return factory


def _require_certified_boot(config: RuntimeConfig) -> None:
    if not config.boot_record.is_certified:
        raise UncertifiedBootRecordError(
            "a loader-certified boot record is required; runtime factory was not "
            "invoked"
        )


def run_with_factory(
    config: RuntimeConfig,
    factory: RuntimeFactory,
    *,
    install_interrupt_handler: bool = False,
) -> None:
    """Run a real injected data plane; cleanup is attempted even after start fails."""

    if not isinstance(config, RuntimeConfig):
        raise TypeError("config must be RuntimeConfig")
    if not callable(factory):
        raise TypeError("factory must be callable")
    if not isinstance(install_interrupt_handler, bool):
        raise TypeError("install_interrupt_handler must be a boolean")
    _require_certified_boot(config)
    cancellation = CancellationToken()
    counters = RuntimeCounters()
    runtime = factory(config, cancellation, counters)
    if not isinstance(runtime, RuntimeHandle):
        raise TypeError("runtime factory must return a RuntimeHandle")
    try:
        runtime.start()
        # The launcher can mark its process group Ctrl-C-ignored.  Restore the
        # coordinator only after runtime children have inherited that flag, so
        # a later console event enters Python cleanup instead of killing the
        # device/Culture processes ahead of their owners.
        if install_interrupt_handler:
            _install_platform_interrupt_handler()
        runtime.wait()
    except KeyboardInterrupt:
        # The production runtime exposes an evidence-backed interrupt gate, so
        # Ctrl-C is a clean completion only after its durable receipt exists.
        accept_interrupt = getattr(runtime, "accept_keyboard_interrupt", None)
        if callable(accept_interrupt):
            accept_interrupt()
        cancellation.cancel()
    finally:
        cancellation.cancel()
        runtime.stop()


class RuntimeSmokeProbe:
    """Expose counters from the same real runtime used by the run entry point."""

    def __init__(self, config: RuntimeConfig, factory: RuntimeFactory) -> None:
        if not isinstance(config, RuntimeConfig):
            raise TypeError("config must be a RuntimeConfig")
        if not callable(factory):
            raise TypeError("factory must be callable")
        self._config = config
        self._factory = factory
        self._cancellation = CancellationToken()
        self._counters = RuntimeCounters()
        self._runtime: RuntimeHandle | None = None
        self._state = "new"
        self._lock = RLock()
        # Serialise lifecycle ownership without holding the state lock across
        # factory or runtime callbacks. RLock lets a reentrant stop fail with
        # a useful error instead of deadlocking inside the callback.
        self._transition_lock = RLock()
        self._stop_requested = False

    def start(self) -> None:
        with self._transition_lock:
            with self._lock:
                if self._state != "new":
                    raise RuntimeError(f"cannot start smoke probe from {self._state!r}")
                _require_certified_boot(self._config)
                self._state = "starting"

            runtime: RuntimeHandle | None = None
            try:
                candidate = self._factory(
                    self._config,
                    self._cancellation,
                    self._counters,
                )
                if not isinstance(candidate, RuntimeHandle):
                    raise TypeError("runtime factory must return a RuntimeHandle")
                runtime = candidate
                with self._lock:
                    self._runtime = runtime
                    cancelled = self._stop_requested
                if cancelled or self._cancellation.cancelled:
                    raise LifecycleCancelled("smoke probe startup was cancelled")

                runtime.start()

                with self._lock:
                    if self._stop_requested or self._cancellation.cancelled:
                        cancelled = True
                    else:
                        cancelled = False
                        self._state = "running"
                if cancelled:
                    # Background services can fail during a successful-looking
                    # start() return and cancel the shared token. Ask the
                    # concrete runtime for the originating failure before
                    # reducing that evidence to a generic cancellation.
                    health_check = getattr(runtime, "raise_if_failed", None)
                    if callable(health_check):
                        health_check()
                    raise LifecycleCancelled("smoke probe startup was cancelled")
            except BaseException:
                self._cancellation.cancel()
                cleanup_failed = False
                try:
                    if runtime is not None:
                        runtime.stop()
                except BaseException:
                    cleanup_failed = True
                    raise
                finally:
                    with self._lock:
                        self._state = "stop_failed" if cleanup_failed else "stopped"
                raise

    def snapshot(self) -> Mapping[str, int]:
        with self._lock:
            if self._state != "running" or self._stop_requested:
                raise RuntimeError("smoke probe counters require a running runtime")
            runtime = self._runtime
        if runtime is None:
            raise RuntimeError("smoke probe has no owned runtime")
        health_check = getattr(runtime, "raise_if_failed", None)
        if callable(health_check):
            health_check()
        if self._cancellation.cancelled:
            raise LifecycleCancelled(
                "runtime cancelled before smoke sampling completed"
            )
        return self._counters.snapshot()

    def stop(self) -> None:
        with self._lock:
            if self._state == "stopped":
                return
            # Publish the request before waiting for transition ownership. A
            # blocking start callback can observe cancellation immediately.
            self._stop_requested = True
            self._cancellation.cancel()

        with self._transition_lock:
            with self._lock:
                if self._state == "stopped":
                    return
                if self._state == "new":
                    self._state = "stopped"
                    return
                if self._state == "starting":
                    raise RuntimeError(
                        "cannot stop smoke probe reentrantly during startup"
                    )
                if self._state == "stopping":
                    raise RuntimeError(
                        "cannot stop smoke probe reentrantly during shutdown"
                    )
                runtime = self._runtime
                self._state = "stopping"
            try:
                if runtime is not None:
                    runtime.stop()
            except BaseException:
                with self._lock:
                    self._state = "stop_failed"
                raise
            else:
                with self._lock:
                    self._state = "stopped"


def create_smoke_probe() -> RuntimeSmokeProbe:
    """Build the default smoke probe, but only from an explicit real factory."""

    configured_path = os.environ.get(_RUNTIME_CONFIG_ENV)
    config_path = Path(configured_path) if configured_path else _DEFAULT_RUNTIME_CONFIG
    config = load_runtime_config(config_path)
    if config.runtime_factory is None:
        raise RuntimeFactoryUnavailableError(
            "the smoke command has no real RuntimeFactory; set runtime_factory in "
            f"{config.source_path} or point {_RUNTIME_CONFIG_ENV} at a wired config"
        )
    return RuntimeSmokeProbe(config, _load_factory(config.runtime_factory))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--runtime-factory",
        help="real integration factory as module:attribute",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="validate all referenced control-plane configuration without starting",
    )
    args = parser.parse_args(argv)
    config = load_runtime_config(args.config)
    if args.validate_only:
        print(f"runtime config valid: {config.run_id} ({config.source_path})")
        return 0

    reference = args.runtime_factory or config.runtime_factory
    if reference is None:
        raise RuntimeFactoryUnavailableError(
            "runtime config is valid, but no real RuntimeFactory is supplied; "
            "WP-12 collection/learner wiring is not complete"
        )
    run_with_factory(
        config,
        _load_factory(reference),
        install_interrupt_handler=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "RuntimeFactory",
    "RuntimeFactoryUnavailableError",
    "RuntimeHandle",
    "RuntimeSmokeProbe",
    "create_smoke_probe",
    "main",
    "run_with_factory",
]
