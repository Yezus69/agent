"""Runtime ownership of earned Tier-A anchor publication and recovery."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
from threading import RLock
from contextlib import AbstractContextManager
from typing import Protocol
from uuid import uuid4

from autodidact.contracts import PlaceNode
from autodidact.culture.scene_anchor import (
    ANCHOR_MANIFEST_NAME,
    AnchorCultureClient,
    AnchorRuntimeLineage,
    DurableAnchorDevice,
    EarnedAnchorOrigin,
    LoadedSceneAnchor,
    PowerOnAnchorOrigin,
    SceneAnchorCandidateRejected,
    load_scene_anchor,
    mint_scene_anchor,
)
from autodidact.memory import AnchorRecord, Ledger
from autodidact.selfplay.archive import (
    EarnedState,
    FrontierArchive,
    ReachabilityLineage,
    TierAAnchorReference,
    TierACaptureIntent,
)


class AnchorPublicationError(RuntimeError):
    """An earned anchor could not be made durable across all three stores."""


class ActiveLineageAuthority(Protocol):
    """Resolve the one live lineage currently bound to an exact device."""

    def require_active(self, device: object) -> ReachabilityLineage: ...

    def lease_active(
        self,
        device: object,
    ) -> AbstractContextManager[ReachabilityLineage]: ...


def _positive_observation_time(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("observed_t_game_ms must be a non-negative integer")
    return value


def _checked_reference(
    reference: TierAAnchorReference,
) -> LoadedSceneAnchor:
    loaded = load_scene_anchor(reference.manifest_ref)
    mismatches: list[str] = []
    if loaded.manifest.anchor_id != reference.anchor_id:
        mismatches.append("anchor_id")
    if loaded.manifest_sha256 != reference.manifest_sha256:
        mismatches.append("manifest_sha256")
    if loaded.manifest.state_sha256 != reference.state_sha256:
        mismatches.append("state_sha256")
    if loaded.manifest.lineage != reference.runtime_lineage:
        mismatches.append("runtime_lineage")
    if mismatches:
        raise AnchorPublicationError(
            "durable anchor reference does not match its manifest: "
            + ", ".join(mismatches)
        )
    return loaded


def _reference_from_loaded(loaded: LoadedSceneAnchor) -> TierAAnchorReference:
    return TierAAnchorReference(
        anchor_id=loaded.manifest.anchor_id,
        manifest_ref=str(loaded.manifest_path),
        manifest_sha256=loaded.manifest_sha256,
        state_sha256=loaded.manifest.state_sha256,
        runtime_lineage=loaded.manifest.lineage,
    )


class _RuntimeAnchorCapture:
    """One archive capability bound to a specific live device observation."""

    def __init__(
        self,
        client: AnchorCultureClient,
        device: DurableAnchorDevice,
        destination: Path,
        lineage: AnchorRuntimeLineage,
    ) -> None:
        self._client = client
        self._device = device
        self._destination = destination
        self._lineage = lineage

    def capture_earned_anchor(self) -> TierAAnchorReference:
        if self._destination.exists():
            raise AnchorPublicationError(
                "capture destination already exists before live device capture: "
                f"{self._destination}"
            )
        published = mint_scene_anchor(
            self._client,
            self._device,
            self._destination,
            lineage=self._lineage,
        )
        loaded = load_scene_anchor(published)
        if loaded.manifest.lineage != self._lineage:
            raise AnchorPublicationError(
                "existing anchor publication belongs to another runtime lineage"
            )
        return _reference_from_loaded(loaded)


class RuntimeAnchorCoordinator:
    """Publish an earned state to artifacts, archive, then append-only ledger.

    One P-ORCH writer owns capture.  Before touching the device it journals an
    exact destination and reachability intent in the frontier database.  On a
    restart, :meth:`reconcile` considers only those durable intents: it never
    discovers or trusts an artifact by scanning a directory.  Archive and
    ledger closure then proceed in that order before consumers are resumed.
    """

    def __init__(
        self,
        archive: FrontierArchive,
        ledger: Ledger,
        client: AnchorCultureClient,
        artifact_root: str | Path,
        *,
        lineage_scope: ActiveLineageAuthority,
    ) -> None:
        if not isinstance(archive, FrontierArchive):
            raise TypeError("archive must be a FrontierArchive")
        if not isinstance(ledger, Ledger):
            raise TypeError("ledger must be a Ledger")
        if not callable(getattr(client, "complete_model", None)):
            raise TypeError("client must provide complete_model()")
        if not callable(getattr(lineage_scope, "lease_active", None)):
            raise TypeError("lineage_scope must provide lease_active()")
        root = Path(artifact_root).expanduser().resolve()
        if root.exists() and not root.is_dir():
            raise ValueError("artifact_root must be a directory path")
        self._archive = archive
        self._ledger = ledger
        self._client = client
        self._lineage_scope = lineage_scope
        self._artifact_root = root
        self._lock = RLock()
        self._ready = False

    def capture_first(
        self,
        place_node: PlaceNode,
        device: DurableAnchorDevice,
        *,
        observed_t_game_ms: int,
    ) -> EarnedState:
        """Capture the current agent-reached state and close its durable record."""

        observed = _positive_observation_time(observed_t_game_ms)
        if type(place_node) is not PlaceNode:
            raise TypeError("place_node must be the canonical PlaceNode")
        exclusive_capture = getattr(device, "exclusive_anchor_capture", None)
        if not callable(exclusive_capture):
            raise TypeError("device must provide exclusive_anchor_capture()")
        with self._lock:
            self._require_ready()
            self._assert_store_agreement()
            try:
                with (
                    self._lineage_scope.lease_active(device) as lineage,
                    exclusive_capture(),
                ):
                    runtime_lineage = self._runtime_lineage(
                        lineage,
                        place_node,
                        observed,
                    )
                    intent_id = f"anchor_intent_{uuid4().hex}"
                    destination = self._destination(runtime_lineage, intent_id)
                    if destination.exists():
                        raise AnchorPublicationError(
                            "refusing an artifact that predates its durable capture "
                            f"intent: {destination}"
                        )
                    reserved = self._archive.reserve_tier_a_capture(
                        lineage,
                        place_node,
                        device=device,
                        observed_at_ms=observed,
                        intent_id=intent_id,
                        manifest_ref=str(destination / ANCHOR_MANIFEST_NAME),
                    )
                    if isinstance(reserved, EarnedState):
                        entry = reserved
                    else:
                        capture = _RuntimeAnchorCapture(
                            self._client,
                            device,
                            Path(reserved.manifest_ref).parent,
                            runtime_lineage,
                        )
                        try:
                            reference = capture.capture_earned_anchor()
                        except SceneAnchorCandidateRejected:
                            # Scene stability is evidence, not infrastructure.
                            # A candidate may truthfully pass the trigger gate
                            # and fail either recheck as gameplay advances. The
                            # mint has removed its staging directory; close the
                            # journaled intent so another live observation can
                            # try without weakening publication failures.
                            self._archive.abandon_tier_a_capture(
                                reserved,
                                reason="scene_gate_candidate_rejected",
                            )
                            raise
                        entry = self._archive.complete_tier_a_capture(
                            reserved,
                            reference,
                        )
                self._ensure_ledger_entries((entry,))
                return entry
            except SceneAnchorCandidateRejected:
                # The intent is durably closed and no archive/ledger authority
                # was published. Preserve readiness for the next candidate.
                try:
                    self._assert_store_agreement()
                except BaseException:
                    self._ready = False
                    raise
                self._ready = True
                raise
            except BaseException:
                self._ready = False
                raise

    def reconcile(self) -> tuple[AnchorRecord, ...]:
        """Close archive-first publications left by an interrupted process."""

        with self._lock:
            self._ready = False
            self._archive.verify_integrity()
            self._ledger.verify_integrity()
            self._recover_pending_intents()
            self._archive.verify_integrity()
            self._assert_store_agreement(allow_archive_only=True)
            records = self._ensure_ledger_entries(self._archive.entries())
            self._assert_store_agreement()
            self._ready = True
            return records

    def _recover_pending_intents(self) -> None:
        for intent in self._archive.pending_tier_a_captures():
            try:
                manifest_path = self._managed_intent_manifest(intent)
            except AnchorPublicationError:
                self._archive.abandon_tier_a_capture(
                    intent,
                    reason="intent_destination_invalid",
                )
                raise
            if not manifest_path.is_file():
                self._remove_abandoned_staging(manifest_path)
                # No durable state exists to recover. Closing the intent lets a
                # later live scene observation authorize a fresh destination.
                self._archive.abandon_tier_a_capture(
                    intent,
                    reason="artifact_missing_or_incomplete",
                )
                continue
            try:
                loaded = load_scene_anchor(manifest_path)
                reference = _reference_from_loaded(loaded)
                self._archive.complete_tier_a_capture(intent, reference)
            except Exception as error:
                # Preserve both the bad artifact and its immutable intent for
                # audit, but do not let either poison future live capture.
                self._archive.abandon_tier_a_capture(
                    intent,
                    reason="artifact_invalid_or_mismatched",
                )
                raise AnchorPublicationError(
                    f"capture intent {intent.intent_id!r} has an invalid or "
                    "mismatched artifact"
                ) from error

    def _remove_abandoned_staging(self, manifest_path: Path) -> None:
        destination = manifest_path.parent
        staging = destination.parent / f".{destination.name}.staging"
        if not staging.exists():
            return
        try:
            resolved = staging.resolve(strict=True)
        except (OSError, RuntimeError, ValueError) as error:
            raise AnchorPublicationError(
                "cannot resolve the journaled anchor staging directory"
            ) from error
        if not resolved.is_relative_to(self._artifact_root) or not staging.is_dir():
            raise AnchorPublicationError(
                "journaled anchor staging path escapes artifact_root or is not a "
                "directory"
            )
        try:
            shutil.rmtree(staging)
        except OSError as error:
            raise AnchorPublicationError(
                "cannot remove the incomplete journaled anchor staging directory"
            ) from error

    def restore_earned(self, device: DurableAnchorDevice, entry: EarnedState) -> str:
        """Restore only an archive-owned Tier-A state after reconciliation."""

        with self._lock:
            self._require_ready()
            self._assert_store_agreement()
            owned = self._archive.require_owned(entry)
            reference = owned.return_reference
            if not isinstance(reference, TierAAnchorReference):
                raise AnchorPublicationError("earned reset requires a Tier-A anchor")
            loaded = self._checked_entry(owned)
            slot = device.restore_anchor(loaded.state_path)
            if not isinstance(slot, str) or not slot or slot.strip() != slot:
                raise AnchorPublicationError(
                    "device restore_anchor() did not return a usable local slot"
                )
            return slot

    def load_earned(self, entry: EarnedState) -> LoadedSceneAnchor:
        """Return the fully checked artifact behind one archive-owned anchor."""

        with self._lock:
            self._require_ready()
            self._assert_store_agreement()
            owned = self._archive.require_owned(entry)
            return self._checked_entry(owned)

    def _require_ready(self) -> None:
        if not self._ready:
            raise AnchorPublicationError(
                "anchor coordinator is not reconciled; call reconcile() before use"
            )

    def _assert_store_agreement(self, *, allow_archive_only: bool = False) -> None:
        archive_entries = {
            entry.return_reference.anchor_id: entry
            for entry in self._archive.entries()
            if isinstance(entry.return_reference, TierAAnchorReference)
        }
        ledger_anchor_ids: set[str] = set()
        for stored in self._ledger.records(kind="anchor"):
            payload = stored.payload
            if not isinstance(payload, AnchorRecord):
                raise AnchorPublicationError("ledger anchor row has the wrong payload")
            ledger_anchor_ids.add(payload.anchor_id)
            entry = archive_entries.get(payload.anchor_id)
            if entry is None:
                raise AnchorPublicationError(
                    f"ledger anchor {payload.anchor_id!r} has no frontier entry"
                )
            reference = entry.return_reference
            assert isinstance(reference, TierAAnchorReference)
            expected = self._record(reference, self._checked_entry(entry))
            if payload != expected:
                raise AnchorPublicationError(
                    f"ledger anchor {payload.anchor_id!r} conflicts with the archive"
                )
        if not allow_archive_only:
            missing = sorted(set(archive_entries) - ledger_anchor_ids)
            if missing:
                raise AnchorPublicationError(
                    "frontier archive has anchors missing from the ledger: "
                    + ", ".join(repr(anchor_id) for anchor_id in missing)
                )

    def _runtime_lineage(
        self,
        lineage: ReachabilityLineage,
        place_node: PlaceNode,
        observed_t_game_ms: int,
    ) -> AnchorRuntimeLineage:
        if not isinstance(lineage, ReachabilityLineage):
            raise TypeError("lineage must be a ReachabilityLineage")
        if lineage.root_entry_id is None:
            origin = PowerOnAnchorOrigin()
        else:
            root = self._archive.get(lineage.root_entry_id)
            if root is None or not isinstance(
                root.return_reference,
                TierAAnchorReference,
            ):
                raise AnchorPublicationError(
                    "runtime lineage does not resolve to a durable Tier-A parent"
                )
            reference = root.return_reference
            origin = EarnedAnchorOrigin(
                anchor_id=reference.anchor_id,
                manifest_sha256=reference.manifest_sha256,
                state_sha256=reference.state_sha256,
            )
        return AnchorRuntimeLineage(
            lineage_id=lineage.lineage_id,
            run_id=lineage.run_id,
            place_node=place_node.node_id,
            episode_meta=lineage.episode_meta,
            origin=origin,
            observed_t_game_ms=observed_t_game_ms,
        )

    def _destination(
        self,
        lineage: AnchorRuntimeLineage,
        intent_id: str,
    ) -> Path:
        return self._derived_destination(
            run_id=lineage.run_id,
            lineage_id=lineage.lineage_id,
            place_node=lineage.place_node,
            observed_t_game_ms=lineage.observed_t_game_ms,
            intent_id=intent_id,
        )

    def _derived_destination(
        self,
        *,
        run_id: str,
        lineage_id: str,
        place_node: str,
        observed_t_game_ms: int,
        intent_id: str,
    ) -> Path:
        identity = "\0".join(
            (
                run_id,
                lineage_id,
                place_node,
                str(observed_t_game_ms),
                intent_id,
            )
        ).encode("utf-8")
        digest = hashlib.sha256(identity).hexdigest()
        return self._artifact_root / f"capture_{digest}"

    def _managed_intent_manifest(self, intent: TierACaptureIntent) -> Path:
        expected = (
            self._derived_destination(
                run_id=intent.run_id,
                lineage_id=intent.lineage_id,
                place_node=intent.place_node.node_id,
                observed_t_game_ms=intent.observed_at_ms,
                intent_id=intent.intent_id,
            )
            / ANCHOR_MANIFEST_NAME
        )
        declared = Path(intent.manifest_ref)
        if declared != expected:
            raise AnchorPublicationError(
                f"capture intent {intent.intent_id!r} does not name its derived "
                "managed destination"
            )
        try:
            resolved = declared.resolve(strict=False)
        except (OSError, RuntimeError, ValueError) as error:
            raise AnchorPublicationError(
                f"capture intent {intent.intent_id!r} has an invalid destination"
            ) from error
        if not resolved.is_relative_to(self._artifact_root):
            raise AnchorPublicationError(
                f"capture intent {intent.intent_id!r} escapes artifact_root"
            )
        return declared

    def _checked_entry(self, entry: EarnedState) -> LoadedSceneAnchor:
        intent = self._archive.completed_capture_intent(entry)
        expected_manifest = self._managed_intent_manifest(intent)
        reference = entry.return_reference
        if not isinstance(reference, TierAAnchorReference):
            raise AnchorPublicationError("frontier entry is not a Tier-A anchor")
        if Path(reference.manifest_ref) != expected_manifest:
            raise AnchorPublicationError(
                "frontier anchor does not name its authorized managed destination"
            )
        return _checked_reference(reference)

    def _ensure_ledger_entries(
        self,
        candidates: tuple[EarnedState, ...],
    ) -> tuple[AnchorRecord, ...]:
        all_entries = {entry.entry_id: entry for entry in self._archive.entries()}
        ensured: dict[str, AnchorRecord] = {}
        visiting: set[str] = set()

        def ensure(entry: EarnedState) -> None:
            reference = entry.return_reference
            if not isinstance(reference, TierAAnchorReference):
                return
            if entry.entry_id in ensured:
                return
            if entry.entry_id in visiting:
                raise AnchorPublicationError("frontier anchor lineage contains a cycle")
            visiting.add(entry.entry_id)
            if entry.root_entry_id is not None:
                parent = all_entries.get(entry.root_entry_id)
                if parent is None:
                    raise AnchorPublicationError(
                        "frontier anchor lineage has a missing parent entry"
                    )
                ensure(parent)
            loaded = self._checked_entry(entry)
            record = self._record(reference, loaded)
            self._ledger.append_anchor(record)
            ensured[entry.entry_id] = record
            visiting.remove(entry.entry_id)

        for candidate in candidates:
            ensure(candidate)
        return tuple(ensured.values())

    @staticmethod
    def _record(
        reference: TierAAnchorReference,
        loaded: LoadedSceneAnchor,
    ) -> AnchorRecord:
        runtime = reference.runtime_lineage
        parent_id: str | None = None
        parent_manifest: str | None = None
        parent_state: str | None = None
        if isinstance(runtime.origin, EarnedAnchorOrigin):
            parent_id = runtime.origin.anchor_id
            parent_manifest = runtime.origin.manifest_sha256
            parent_state = runtime.origin.state_sha256
        return AnchorRecord(
            anchor_id=reference.anchor_id,
            lineage_id=runtime.lineage_id,
            run_id=runtime.run_id,
            place_node=runtime.place_node,
            episode=runtime.episode_meta,
            origin=runtime.origin.kind,
            parent_anchor_id=parent_id,
            parent_manifest_sha256=parent_manifest,
            parent_state_sha256=parent_state,
            observed_t_game_ms=runtime.observed_t_game_ms,
            manifest_ref=str(loaded.manifest_path),
            manifest_sha256=loaded.manifest_sha256,
            state_sha256=loaded.manifest.state_sha256,
        )


__all__ = [
    "AnchorPublicationError",
    "RuntimeAnchorCoordinator",
]
