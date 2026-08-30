from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from autodidact.contracts import EpisodeMeta
from autodidact.orchestrator import (
    ActiveSeedLineageError,
    CancellationToken,
    RuntimeAnchorCoordinator,
    RuntimeSeedLineageScope,
    RuntimeSeedStartController,
    SeedStartCancelled,
)
from autodidact.orchestrator.boot import BootRecordReplayer
from autodidact.selfplay import EarnedState, FrontierArchive


class _BootAuthority(BootRecordReplayer):
    """Narrow test double that still satisfies the concrete authority check."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, CancellationToken | None]] = []

    def replay(
        self,
        device: object,
        *,
        cancellation: CancellationToken | None = None,
    ) -> object:
        self.calls.append((device, cancellation))
        return object()


class _AnchorAuthority(RuntimeAnchorCoordinator):
    """Narrow test double for the separately tested archive restore boundary."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, EarnedState]] = []

    def restore_earned(self, device: object, entry: EarnedState) -> str:
        self.calls.append((device, entry))
        return "restored"


def _episode(episode_id: str) -> EpisodeMeta:
    return EpisodeMeta(
        episode_id=episode_id,
        source="director_seed",
        config_hash="config:test",
        adapter="sm64",
        speed_x=1.0,
        save_slot_origin=None,
    )


def test_runtime_seed_start_uses_one_shared_cancellation_boundary() -> None:
    boot = _BootAuthority()
    anchors = _AnchorAuthority()
    cancellation = CancellationToken()
    starts = RuntimeSeedStartController(
        boot,
        anchors,
        cancellation=cancellation,
    )
    device = object()
    anchor = cast(EarnedState, object())

    starts.start_from_boot(device)
    starts.start_from_earned(device, anchor)

    assert boot.calls == [(device, cancellation)]
    assert anchors.calls == [(device, anchor)]

    cancellation.cancel()
    with pytest.raises(SeedStartCancelled, match="before device restore"):
        starts.start_from_earned(device, anchor)
    assert anchors.calls == [(device, anchor)]


def test_runtime_seed_lineage_scope_is_unique_and_exception_safe(
    tmp_path: Path,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    lineage = archive.begin_power_on_episode(
        _episode("episode_scope"),
        run_id="run_scope",
    )
    scope = RuntimeSeedLineageScope(archive)
    device = object()

    with pytest.raises(ActiveSeedLineageError, match="no active"):
        scope.require_active(device)

    with scope.activate(lineage, device):
        assert scope.require_active(device) == lineage
        with pytest.raises(ActiveSeedLineageError, match="already has"):
            with scope.activate(lineage, device):
                pass
        assert scope.require_active(device) == lineage

    with pytest.raises(ActiveSeedLineageError, match="no active"):
        scope.require_active(device)
    archive.close()


def test_runtime_seed_lineage_scope_cleans_up_after_worker_failure(
    tmp_path: Path,
) -> None:
    archive = FrontierArchive(tmp_path / "frontier.sqlite")
    lineage = archive.begin_power_on_episode(
        _episode("episode_failure"),
        run_id="run_scope",
    )
    scope = RuntimeSeedLineageScope(archive)
    device = object()

    with pytest.raises(RuntimeError, match="worker failed"):
        with scope.activate(lineage, device):
            raise RuntimeError("worker failed")

    with pytest.raises(ActiveSeedLineageError, match="no active"):
        scope.require_active(device)
    archive.close()
