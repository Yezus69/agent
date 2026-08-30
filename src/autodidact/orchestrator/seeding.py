"""Runtime-owned start authority for S1 seed episodes."""

from __future__ import annotations

from contextlib import contextmanager
from threading import RLock
from typing import cast, Iterator, Protocol

from autodidact.culture.scene_anchor import DurableAnchorDevice
from autodidact.selfplay import EarnedState, FrontierArchive, ReachabilityLineage

from .anchors import RuntimeAnchorCoordinator
from .boot import BootDevice, BootRecordReplayer
from .lifecycle import CancellationToken


class RuntimeSeedDevice(BootDevice, DurableAnchorDevice, Protocol):
    """Device surface shared by certified boot and earned-anchor starts."""


class SeedStartCancelled(RuntimeError):
    """Cancellation refused a seed start before its device was mutated."""


class ActiveSeedLineageError(RuntimeError):
    """A device has no unique active seed lineage."""


class RuntimeSeedLineageScope:
    """Thread-safe device-to-lineage binding for runtime scene observers."""

    def __init__(self, archive: FrontierArchive) -> None:
        if not isinstance(archive, FrontierArchive):
            raise TypeError("archive must be a FrontierArchive")
        self._archive = archive
        self._lock = RLock()
        self._active: dict[int, tuple[object, ReachabilityLineage]] = {}

    @contextmanager
    def activate(
        self,
        lineage: ReachabilityLineage,
        device: object,
    ) -> Iterator[None]:
        if not isinstance(lineage, ReachabilityLineage):
            raise TypeError("lineage must be a ReachabilityLineage")
        key = id(device)
        with self._lock:
            if key in self._active:
                raise ActiveSeedLineageError(
                    "device already has an active seed lineage"
                )
            active_lineage = self._archive.activate_lineage(
                lineage,
                device=device,
            )
            self._active[key] = (device, active_lineage)
        try:
            yield
        finally:
            with self._lock:
                active = self._active.get(key)
                if active is None or active[0] is not device:
                    raise ActiveSeedLineageError(
                        "active seed lineage changed before scope exit"
                    )
                del self._active[key]
            self._archive.deactivate_lineage(
                active_lineage,
                device=device,
            )

    def require_active(self, device: object) -> ReachabilityLineage:
        """Return the lineage a scene-gate monitor must use for capture."""

        with self._lock:
            active = self._active.get(id(device))
            if active is None or active[0] is not device:
                raise ActiveSeedLineageError("device has no active seed lineage")
            return self._archive.require_active_lineage(
                active[1],
                device=device,
            )

    @contextmanager
    def lease_active(self, device: object) -> Iterator[ReachabilityLineage]:
        """Keep one exact runtime binding active until its operation finishes."""

        with self._lock:
            active = self._active.get(id(device))
            if active is None or active[0] is not device:
                raise ActiveSeedLineageError("device has no active seed lineage")
            with self._archive.active_lineage_lease(
                active[1],
                device=device,
            ) as lineage:
                yield lineage


class RuntimeSeedStartController:
    """Bind S1 starts to certified power-on replay or archive ownership."""

    def __init__(
        self,
        boot: BootRecordReplayer,
        anchors: RuntimeAnchorCoordinator,
        *,
        cancellation: CancellationToken | None = None,
    ) -> None:
        if not isinstance(boot, BootRecordReplayer):
            raise TypeError("boot must be a BootRecordReplayer")
        if not isinstance(anchors, RuntimeAnchorCoordinator):
            raise TypeError("anchors must be a RuntimeAnchorCoordinator")
        if cancellation is not None and not isinstance(
            cancellation,
            CancellationToken,
        ):
            raise TypeError("cancellation must be a CancellationToken")
        self._boot = boot
        self._anchors = anchors
        self._cancellation = cancellation or CancellationToken()

    def start_from_boot(self, device: object) -> None:
        """Reset to the certified baseline and replay the bounded boot record."""

        self._boot.replay(
            cast(RuntimeSeedDevice, device),
            cancellation=self._cancellation,
        )

    def start_from_earned(self, device: object, anchor: EarnedState) -> None:
        """Restore only an archive-owned, reconciled Tier-A state."""

        if self._cancellation.cancelled:
            raise SeedStartCancelled(
                "earned seed start was cancelled before device restore"
            )
        self._anchors.restore_earned(
            cast(RuntimeSeedDevice, device),
            anchor,
        )


__all__ = [
    "ActiveSeedLineageError",
    "RuntimeSeedDevice",
    "RuntimeSeedLineageScope",
    "RuntimeSeedStartController",
    "SeedStartCancelled",
]
