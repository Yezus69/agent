from __future__ import annotations

from pathlib import Path

import pytest

from autodidact.orchestrator._yaml import MAX_CONTROL_YAML_BYTES
from autodidact.orchestrator.boot import BootReplayError, load_boot_record
from autodidact.orchestrator.config import (
    RuntimeConfigurationError,
    load_runtime_config,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_CONFIG = REPO_ROOT / "configs" / "runs" / "sm64_m1.yaml"


def test_boot_yaml_rejects_duplicate_keys_at_nested_depth(tmp_path: Path) -> None:
    document = tmp_path / "boot.yaml"
    document.write_text(
        """
schema_version: 1
game: sm64
tick_hz: 30
certification:
  status: uncertified
  status: certified
max_actions: 1
max_simulated_ms: 1000
max_wall_seconds: 5.0
steps: []
""".lstrip(),
        encoding="utf-8",
    )

    with pytest.raises(BootReplayError, match="duplicate mapping key 'status'"):
        load_boot_record(document)


def test_runtime_yaml_rejects_duplicate_top_level_keys(tmp_path: Path) -> None:
    document = tmp_path / "run.yaml"
    document.write_text(
        RUNTIME_CONFIG.read_text(encoding="utf-8") + "\nrun_id: shadowed\n",
        encoding="utf-8",
    )

    with pytest.raises(
        RuntimeConfigurationError,
        match="duplicate mapping key 'run_id'",
    ):
        load_runtime_config(document)


def test_control_yaml_is_size_bounded_before_parsing(tmp_path: Path) -> None:
    document = tmp_path / "boot.yaml"
    with document.open("wb") as stream:
        stream.truncate(MAX_CONTROL_YAML_BYTES + 1)

    with pytest.raises(BootReplayError, match="exceeds its size limit"):
        load_boot_record(document)
