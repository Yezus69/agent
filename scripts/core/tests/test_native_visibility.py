"""GOLDEN — watched-run flags select one slot without weakening its wire."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    sys.path.insert(0, str(entry))

from mind import fleet as fleet_module  # noqa: E402
from mind.trainer import _native_state_compatible  # noqa: E402
from sm64rl.backend2 import Sm64Process  # noqa: E402
from sm64rl.env import eval_process_factory as factories  # noqa: E402


def test_visible_instance_validation_precedes_native_loading() -> None:
    try:
        factories.EvalSavestateSm64ProcessFactory(
            REPO, connect_timeout_seconds=1.0, visible_instance_id=-1)
    except ValueError as error:
        assert "visible_instance_id" in str(error)
    else:
        raise AssertionError("negative visible slot was accepted")
    print("PASS visible slot validation is independent of native artifacts")


def test_native_savestate_identity_is_platform_strict() -> None:
    windows = {"platform": "win32", "artifact_sha256": "a" * 64}
    mac = {"platform": "darwin", "artifact_sha256": "b" * 64}
    assert _native_state_compatible(None, None)
    assert _native_state_compatible(windows, dict(windows))
    assert _native_state_compatible(None, windows)  # legacy Windows lineage
    assert not _native_state_compatible(None, mac)
    assert not _native_state_compatible(windows, mac)
    print("PASS foreign raw savestates cannot cross native builds")


def test_visible_strict_process_environment() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        process = Sm64Process(
            Path(tmp), executable=Path(tmp) / "native", headless=True,
            visible=True, fast=True, strict_pixels=True, pixels=True,
            exclusive=False)
        env = process._launch_environment(12345)
    assert env["SM64_RL_HEADLESS"] == "1"
    assert env["SM64_RL_HIDDEN"] == "0"
    assert env["SM64_RL_STRICT_PIXELS"] == "1"
    assert env["SM64_RL_PIXELS"] == "1"
    assert env["SM64_RL_FAST"] == "1"
    print("PASS visible-slot env keeps strict pixels + fast mode")


def test_only_selected_instance_is_visible_across_restarts() -> None:
    captured = []

    def fake_process(directory, **kwargs):
        captured.append((Path(directory), kwargs))
        return SimpleNamespace(**kwargs)

    factory = object.__new__(factories.EvalSavestateSm64ProcessFactory)
    factory.artifact = SimpleNamespace(path=Path("/native/sm64"))
    factory.connect_timeout_seconds = 10.0
    factory.sealed_environment_seeds_by_instance = None
    factory.visible_instance_id = 0
    with patch.object(factories, "Sm64Process", side_effect=fake_process):
        factory(0, 0, Path("/tmp/e0-g0"), uuid4())
        factory(1, 0, Path("/tmp/e1-g0"), uuid4())
        factory(0, 1, Path("/tmp/e0-g1"), uuid4())
    assert [kwargs["visible"] for _path, kwargs in captured] == [True, False, True]
    assert all(kwargs["strict_pixels"] for _path, kwargs in captured)
    assert all(kwargs["fast"] for _path, kwargs in captured)
    print("PASS only instance 0 is configured visible across restarts")


def test_fleet_forwards_watched_slot_without_booting_native() -> None:
    fake_pool = SimpleNamespace(start=lambda: None, close=lambda: None)
    with tempfile.TemporaryDirectory() as tmp, \
            patch.object(fleet_module, "EvalSavestateSm64ProcessFactory") \
            as factory_class, \
            patch.object(
                fleet_module.EvalSavestateEnvironmentPool,
                "for_size",
                return_value=fake_pool,
            ):
        fleet_module.Sm64Fleet(Path(tmp), 1, show_window=True,
                               log=lambda _message: None)
    assert factory_class.call_args.kwargs["visible_instance_id"] == 0
    print("PASS --show-window reaches the native factory unchanged")


if __name__ == "__main__":
    test_visible_instance_validation_precedes_native_loading()
    test_native_savestate_identity_is_platform_strict()
    test_visible_strict_process_environment()
    test_only_selected_instance_is_visible_across_restarts()
    test_fleet_forwards_watched_slot_without_booting_native()
    print("ALL PASS native visibility")
