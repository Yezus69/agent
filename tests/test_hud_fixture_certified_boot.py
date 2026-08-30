from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from autodidact.contracts import Action, Observation
from autodidact.culture.hud_fixture import (
    DEFAULT_BOOT_RECORD,
    FileSelectScene,
    GenerationLimits,
    _Deadline,
    _boot_capture_identity,
    _capture_config,
    _restore_file_select_from_certified_boot,
)
from autodidact.orchestrator.boot import load_boot_record


def _observation(value: int) -> Observation:
    high = np.full((360, 640, 3), value, dtype=np.uint8)
    high[10:20, 10:20] = (value + 20) % 255
    return Observation(
        frame_u8=np.ascontiguousarray(high[::4, ::4]),
        frame_hi_u8=high,
        audio_i16=None,
        t_game_ms=value * 33,
    )


@dataclass(frozen=True)
class _Step:
    phase: str
    repeat: int


class _BootReplayer:
    def __init__(self) -> None:
        digest = "a" * 64
        self.record = SimpleNamespace(
            certification=SimpleNamespace(
                status="certified",
                executable_sha256=digest,
                device_manifest_sha256="b" * 64,
            ),
            steps=(_Step("menu", 2), _Step("intro", 1)),
        )
        self.calls = 0

    def replay(self, device: object) -> object:
        self.calls += 1
        device.reset("power_on", None)  # type: ignore[attr-defined]
        device.read()  # type: ignore[attr-defined]
        for _ in range(3):
            device.write(  # type: ignore[attr-defined]
                Action(stick=(0.0, 0.0), buttons=0, chunk_len=1)
            )
            device.read()  # type: ignore[attr-defined]
        return SimpleNamespace(terminal_observation=_observation(3))


class _Device:
    def __init__(self) -> None:
        self.value = 0
        self.restored: list[Path] = []

    def caps(self) -> dict[str, object]:
        return {"adapter": "sm64", "save_states": True}

    def reset(self, _tier: object, _slot: str | None = None) -> None:
        self.value = 0

    def read(self) -> Observation:
        return _observation(self.value)

    def write(self, _action: Action) -> None:
        self.value += 1

    def save_anchor(self, destination: str | Path) -> str:
        path = Path(destination)
        path.write_text(str(self.value), encoding="ascii")
        return str(path)

    def restore_anchor(self, source: str | Path) -> str:
        path = Path(source)
        self.value = int(path.read_text(encoding="ascii"))
        self.restored.append(path)
        return str(path)


class _FileSelectClient:
    def complete_model(self, images, _prompt, response_model, **_kwargs):
        assert response_model is FileSelectScene
        accepted = int(images[0][0, 0, 0]) == 1
        return FileSelectScene(
            select_file_text_visible=accepted,
            file_panels_visible=accepted,
            fresh_file_visible=accepted,
            interactive_cursor_visible=accepted,
            gameplay_hud_visible=False,
            file_select=accepted,
            visible_evidence=(
                "Fresh SELECT FILE panel is visible."
                if accepted
                else "This is not the SELECT FILE screen."
            ),
        )


def test_checked_in_standalone_boot_record_is_loader_certified() -> None:
    loaded = load_boot_record(DEFAULT_BOOT_RECORD)

    assert loaded.is_certified
    assert loaded.source_path == DEFAULT_BOOT_RECORD.resolve()


def test_file_select_is_restored_only_from_certified_boot_trajectory(
    tmp_path: Path,
) -> None:
    replayer = _BootReplayer()
    device = _Device()
    deadline = _Deadline(0.0, 600, lambda: 0.0)

    checkpoint = _restore_file_select_from_certified_boot(
        _FileSelectClient(),  # type: ignore[arg-type]
        device,  # type: ignore[arg-type]
        replayer,  # type: ignore[arg-type]
        tmp_path / "checkpoints",
        deadline,
    )

    assert replayer.calls == 1
    assert checkpoint.name == "menu-observation-001.state"
    assert checkpoint in device.restored
    assert device.value == 1
    assert sorted(path.name for path in checkpoint.parent.iterdir()) == [
        "menu-observation-000.state",
        "menu-observation-001.state",
        "menu-observation-002.state",
    ]


def test_capture_config_binds_certified_boot_identities() -> None:
    replayer = _BootReplayer()
    anchor = SimpleNamespace(
        manifest=SimpleNamespace(
            anchor_id="anchor_" + "c" * 64,
            state_sha256="d" * 64,
            context="sm64-course",
        ),
        manifest_sha256="e" * 64,
    )
    client = SimpleNamespace(
        spec=SimpleNamespace(
            model_id="fixture-model",
            revision="fixture-revision",
            model_file="model.gguf",
            projector_file="projector.gguf",
        )
    )

    config = _capture_config(
        client,  # type: ignore[arg-type]
        anchor,  # type: ignore[arg-type]
        replayer,  # type: ignore[arg-type]
        run_id="run-1",
        speed_x=1.0,
        limits=GenerationLimits(),
        babble_seed=76,
        caps={"adapter": "sm64", "save_states": True},
    )

    assert config["workflow"] == {
        "boot_scope": "certified_declarative_record_to_playable",
        "file_select_access": "restored_verified_boot_trajectory_checkpoint",
        "course_access": "durable_anchor_restore",
        "gameplay_actions": "bounded_seeded_babble",
        "routes": False,
    }
    assert config["boot"] == _boot_capture_identity(replayer)  # type: ignore[arg-type]
    assert config["boot"] == {
        "status": "certified",
        "executable_sha256": "a" * 64,
        "device_manifest_sha256": "b" * 64,
        "menu_observation_indices": [0, 1, 2],
    }
