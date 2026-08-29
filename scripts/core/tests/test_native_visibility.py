"""Window visibility does not change native transport requirements."""

from __future__ import annotations

import hashlib
import json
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

from sm64rl.artifacts import NativeArtifacts  # noqa: E402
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
    other_launcher = dict(mac, launcher_sha256="c" * 64)
    assert _native_state_compatible(None, None)
    assert _native_state_compatible(windows, dict(windows))
    assert _native_state_compatible(None, windows)  # untagged Windows state
    assert not _native_state_compatible(None, mac)
    assert not _native_state_compatible(windows, mac)
    assert not _native_state_compatible(mac, other_launcher)
    print("PASS foreign raw savestates cannot cross native builds")


def test_visible_strict_process_environment() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        process = Sm64Process(
            Path(tmp), executable=Path(tmp) / "native", headless=True,
            visible=True, fast=True, strict_pixels=True, pixels=True,
            exclusive=False, framebuffer_size=(640, 360))
        env = process._launch_environment(12345)
    assert env["SM64_RL_HEADLESS"] == "1"
    assert env["SM64_RL_HIDDEN"] == "0"
    assert env["SM64_RL_STRICT_PIXELS"] == "1"
    assert env["SM64_RL_PIXELS"] == "1"
    assert env["SM64_RL_FAST"] == "1"
    assert env["SM64_RL_WINDOW"] == "640x360"
    print("PASS visible-slot env keeps strict pixels + fast mode")


def test_native_framebuffer_size_defaults_and_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        default = Sm64Process(
            root, executable=root / "native", pixels=True, exclusive=False,
            extra_env={"SM64_RL_WINDOW": "64x48"})
        assert default.framebuffer_size == (320, 240)
        assert default._launch_environment(12345)["SM64_RL_WINDOW"] == "320x240"

        minimum = Sm64Process(
            root, executable=root / "native", pixels=True, exclusive=False,
            framebuffer_size=(64, 48))
        assert minimum._launch_environment(12345)["SM64_RL_WINDOW"] == "64x48"

        maximum = Sm64Process(
            root, executable=root / "native", pixels=True, exclusive=False,
            framebuffer_size=(640, 360))
        assert maximum.framebuffer_size == (640, 360)
        assert maximum._launch_environment(12345)["SM64_RL_WINDOW"] == "640x360"

        invalid = (
            None,
            [320, 240],
            (320,),
            (True, 240),
            (320.0, 240),
            (0, 240),
            (320, -1),
            (63, 48),
            (64, 47),
            (641, 360),
            (640, 361),
        )
        for framebuffer_size in invalid:
            try:
                Sm64Process(
                    root,
                    executable=root / "native",
                    exclusive=False,
                    framebuffer_size=framebuffer_size,
                )
            except (TypeError, ValueError):
                pass
            else:
                raise AssertionError(
                    f"invalid framebuffer_size was accepted: {framebuffer_size!r}"
                )
    print("PASS native framebuffer size is exact, bounded, and ambient-proof")


def test_native_launcher_prepends_without_changing_executable() -> None:
    process = Sm64Process(
        Path("/tmp/instance"), executable=Path("/native/sm64"),
        launcher=Path("/native/sm64-darwin-noaslr"))
    assert process._launch_command() == [
        str(Path("/native/sm64-darwin-noaslr")),
        str(Path("/native/sm64")),
    ]
    direct = Sm64Process(
        Path("/tmp/instance"), executable=Path("/native/sm64"))
    assert direct._launch_command() == [str(Path("/native/sm64"))]
    print("PASS launcher prepend is optional and preserves direct launches")


def test_native_launcher_is_manifest_attested() -> None:
    artifact_bytes = b"native-artifact"
    launcher_bytes = b"darwin-launcher"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "sm64.us.pix").write_bytes(artifact_bytes)
        launcher_path = root / "sm64-darwin-noaslr"
        launcher_path.write_bytes(launcher_bytes)
        manifest = {
            "version": 4,
            "source_revision": "a" * 40,
            "source_clean": True,
            "builder_source_revision": "b" * 40,
            "builder_source_clean": True,
            "builder_script_sha256": "c" * 64,
            "launcher": {
                "file": launcher_path.name,
                "platform": "darwin",
                "sha256": hashlib.sha256(launcher_bytes).hexdigest(),
            },
            "artifacts": [{
                "tag": "pix",
                "file": "sm64.us.pix",
                "sha256": hashlib.sha256(artifact_bytes).hexdigest(),
                "protocol": 2,
                "pixels": True,
                "renderer": "opengl",
                "strict_build": False,
                "savestate": True,
                "realtime": True,
                "rt_protocol": 4,
                "telemetry": "TELEMv1",
                "telem_bytes": 24,
                "seed_handshake": True,
            }],
        }
        (root / "manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8")
        artifacts = NativeArtifacts.load(root)
        assert artifacts.require("pix", savestate=True).path.is_file()
        assert artifacts.require_launcher("darwin").path == launcher_path.resolve()
        launcher_path.write_bytes(b"tampered")
        try:
            artifacts.require_launcher("darwin")
        except RuntimeError as error:
            assert "launcher hash mismatch" in str(error)
        else:
            raise AssertionError("tampered Darwin launcher was accepted")
    print("PASS Darwin launcher identity is sealed by the native manifest")


def test_only_selected_instance_is_visible_across_restarts() -> None:
    captured = []

    def fake_process(directory, **kwargs):
        captured.append((Path(directory), kwargs))
        return SimpleNamespace(**kwargs)

    factory = object.__new__(factories.EvalSavestateSm64ProcessFactory)
    factory.artifact = SimpleNamespace(path=Path("/native/sm64"))
    factory.launcher = Path("/native/sm64-darwin-noaslr")
    factory.launcher_sha256 = "a" * 64
    factory.connect_timeout_seconds = 10.0
    factory.visible_instance_id = 0
    with patch.object(factories, "Sm64Process", side_effect=fake_process):
        factory(0, 0, Path("/tmp/e0-g0"), uuid4())
        factory(1, 0, Path("/tmp/e1-g0"), uuid4())
        factory(0, 1, Path("/tmp/e0-g1"), uuid4())
    assert [kwargs["visible"] for _path, kwargs in captured] == [True, False, True]
    assert all(
        kwargs["launcher"] == Path("/native/sm64-darwin-noaslr")
        for _path, kwargs in captured
    )
    assert all(kwargs["strict_pixels"] for _path, kwargs in captured)
    assert all(kwargs["fast"] for _path, kwargs in captured)
    assert all(
        kwargs["allowed_commands"] == frozenset({"ACTFRAME", "SAVEB", "LOADB"})
        for _path, kwargs in captured
    )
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
    test_native_framebuffer_size_defaults_and_fails_closed()
    test_native_launcher_prepends_without_changing_executable()
    test_native_launcher_is_manifest_attested()
    test_only_selected_instance_is_visible_across_restarts()
    test_fleet_forwards_watched_slot_without_booting_native()
    print("ALL PASS native visibility")
