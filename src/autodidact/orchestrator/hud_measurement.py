"""Run WP-04 only after a live runtime has earned its first course anchor."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
from threading import Event, RLock, Thread
import time

from autodidact.culture.hud_fixture import (
    GenerationLimits,
    generate_hud_fixture,
    load_hud_fixture,
)
from autodidact.memory import AuditRecord, EvidenceRef, Ledger
from autodidact.selfplay import EarnedState, FrontierArchive, TierAAnchorReference

from .boot import BootRecordReplayer
from .runtime_evidence import atomic_write_bytes


class HudMeasurementError(RuntimeError):
    """The runtime WP-04 measurement could not be made durable."""


FixtureGenerator = Callable[..., Path]
AnchorPredicate = Callable[[EarnedState], bool]


def _canonical_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class RuntimeHudMeasurementService:
    """Generate and receipt the live HUD fixture from an earned Tier-A state.

    Training never waits for this service. Its worker discovers the first
    eligible archive entry, verifies that it is a real Tier-A anchor, runs the
    bounded native fixture generator, and appends a content-addressed audit
    receipt. A failed attempt is also preserved as evidence and is retried
    after a bounded delay; it never authorizes a replacement state.
    """

    def __init__(
        self,
        archive: FrontierArchive,
        ledger: Ledger,
        *,
        output_root: str | Path,
        eligible: AnchorPredicate,
        client: object,
        boot_replayer: BootRecordReplayer,
        speed_x: float,
        runtime_cancelled: Callable[[], bool],
        ledger_event_sync: Callable[[], object] | None = None,
        generator: FixtureGenerator = generate_hud_fixture,
        poll_seconds: float = 5.0,
        retry_seconds: float = 60.0,
    ) -> None:
        if not isinstance(archive, FrontierArchive):
            raise TypeError("archive must be FrontierArchive")
        if not isinstance(ledger, Ledger):
            raise TypeError("ledger must be Ledger")
        if not callable(eligible):
            raise TypeError("eligible must be callable")
        if not callable(runtime_cancelled):
            raise TypeError("runtime_cancelled must be callable")
        if type(boot_replayer) is not BootRecordReplayer:
            raise TypeError("boot_replayer must be the certified BootRecordReplayer")
        if ledger_event_sync is not None and not callable(ledger_event_sync):
            raise TypeError("ledger_event_sync must be callable")
        if not callable(generator):
            raise TypeError("generator must be callable")
        if (
            isinstance(speed_x, bool)
            or not isinstance(speed_x, (int, float))
            or float(speed_x) <= 0.0
        ):
            raise ValueError("speed_x must be positive")
        for name, value in (("poll_seconds", poll_seconds), ("retry_seconds", retry_seconds)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or float(value) <= 0.0
            ):
                raise ValueError(f"{name} must be positive")
        selected_root = Path(output_root).expanduser().resolve()
        if selected_root.exists() and not selected_root.is_dir():
            raise ValueError("output_root must be a directory path")
        self._archive = archive
        self._ledger = ledger
        self._output_root = selected_root
        self._eligible = eligible
        self._client = client
        self._boot_replayer = boot_replayer
        self._speed_x = float(speed_x)
        self._runtime_cancelled = runtime_cancelled
        self._ledger_event_sync = ledger_event_sync
        self._generator = generator
        self._poll_seconds = float(poll_seconds)
        self._retry_seconds = float(retry_seconds)
        self._stop = Event()
        self._thread: Thread | None = None
        self._lock = RLock()
        self._errors: deque[str] = deque(maxlen=16)
        self._next_attempt_at: dict[str, float] = {}
        self._successful_anchor_ids: set[str] = set()
        self._terminal_failure: BaseException | None = None

    def start(self) -> None:
        with self._lock:
            if self._thread is not None:
                raise RuntimeError("HUD measurement service is already started")
            self._output_root.mkdir(parents=True, exist_ok=True)
            self._thread = Thread(
                target=self._run_owned,
                name="autodidact-wp04-live-measurement",
                daemon=False,
            )
            self._thread.start()

    def _run_owned(self) -> None:
        try:
            self._run()
        except BaseException as error:
            with self._lock:
                self._terminal_failure = error

    def _run(self) -> None:
        while not self._cancelled():
            candidate = self._candidate()
            if candidate is None:
                self._stop.wait(self._poll_seconds)
                continue
            reference = candidate.return_reference
            assert isinstance(reference, TierAAnchorReference)
            try:
                self._measure(reference)
            except BaseException as error:
                if self._cancelled():
                    return
                self._record_failure(reference, error)
                with self._lock:
                    self._next_attempt_at[reference.anchor_id] = (
                        time.monotonic() + self._retry_seconds
                    )

    def _candidate(self) -> EarnedState | None:
        now = time.monotonic()
        for entry in self._archive.entries():
            reference = entry.return_reference
            if not isinstance(reference, TierAAnchorReference):
                continue
            if not self._eligible(entry):
                continue
            event_id = self._success_event_id(reference.anchor_id)
            receipt = self._ledger.get(event_id)
            if receipt is not None:
                self._validate_success(reference, receipt.payload)
                with self._lock:
                    self._successful_anchor_ids.add(reference.anchor_id)
                return None
            with self._lock:
                retry_at = self._next_attempt_at.get(reference.anchor_id, 0.0)
            return entry if now >= retry_at else None
        return None

    def _validate_success(
        self,
        reference: TierAAnchorReference,
        payload: object,
    ) -> None:
        if not isinstance(payload, AuditRecord):
            raise HudMeasurementError("WP-04 success receipt is not an audit")
        expected_manifest = (
            self._output_root / reference.anchor_id / "manifest.json"
        ).resolve()
        loaded = load_hud_fixture(expected_manifest)
        if loaded.manifest.anchor_id != reference.anchor_id:
            raise HudMeasurementError("WP-04 success fixture changed anchor identity")
        digest = _sha256_file(expected_manifest)
        expected_evidence = EvidenceRef(
            uri=expected_manifest.as_uri(),
            sha256=f"sha256:{digest}",
            note="Schema-v3 zero-skill HUD fixture manifest",
        )
        if (
            payload.audit_id != f"wp04_live_{reference.anchor_id}"
            or payload.subject_id != reference.anchor_id
            or payload.auditor != "autodidact.wp04.live_hud_measurement.v1"
            or payload.evidence != (expected_evidence,)
        ):
            raise HudMeasurementError(
                "WP-04 success receipt no longer matches its durable fixture"
            )

    def _measure(
        self,
        reference: TierAAnchorReference,
    ) -> None:
        destination = self._output_root / reference.anchor_id
        manifest_path = destination / "manifest.json"
        if not manifest_path.is_file():
            if destination.exists():
                raise HudMeasurementError(
                    f"WP-04 destination exists without a manifest: {destination}"
                )
            manifest_path = self._generator(
                destination,
                anchor_manifest=reference.manifest_ref,
                speed_x=self._speed_x,
                limits=GenerationLimits(),
                client=self._client,
                boot_replayer=self._boot_replayer,
                cancelled=self._cancelled,
            )
        loaded = load_hud_fixture(manifest_path)
        if loaded.manifest.anchor_id != reference.anchor_id:
            raise HudMeasurementError(
                "WP-04 fixture does not name its selected earned anchor"
            )
        if loaded.manifest_path != manifest_path.resolve():
            raise HudMeasurementError("WP-04 generator returned a foreign manifest")
        digest = _sha256_file(loaded.manifest_path)
        event_id = self._success_event_id(reference.anchor_id)
        self._ledger.append_audit(
            AuditRecord(
                audit_id=f"wp04_live_{reference.anchor_id}",
                subject_id=reference.anchor_id,
                auditor="autodidact.wp04.live_hud_measurement.v1",
                finding=(
                    "Generated and revalidated the bounded 20-frame live HUD "
                    "measurement from this runtime-earned Tier-A anchor."
                ),
                evidence=(
                    EvidenceRef(
                        uri=loaded.manifest_path.as_uri(),
                        sha256=f"sha256:{digest}",
                        note="Schema-v3 zero-skill HUD fixture manifest",
                    ),
                ),
            ),
            event_id=event_id,
        )
        if self._ledger_event_sync is not None:
            self._ledger_event_sync()
        with self._lock:
            self._successful_anchor_ids.add(reference.anchor_id)
            self._next_attempt_at.pop(reference.anchor_id, None)

    def _record_failure(
        self,
        reference: TierAAnchorReference,
        error: BaseException,
    ) -> None:
        message = f"{type(error).__name__}: {error}"
        payload = _canonical_bytes(
            {
                "anchor_id": reference.anchor_id,
                "error": message,
                "manifest_ref": reference.manifest_ref,
                "schema_version": 1,
            }
        )
        digest = hashlib.sha256(payload).hexdigest()
        evidence_root = self._output_root / "failures"
        evidence_root.mkdir(parents=True, exist_ok=True)
        evidence_path = evidence_root / f"{digest}.json"
        if evidence_path.exists():
            if _sha256_file(evidence_path) != digest:
                raise HudMeasurementError(
                    "content-addressed WP-04 failure evidence is corrupt"
                )
        else:
            atomic_write_bytes(evidence_path, payload)
        if _sha256_file(evidence_path) != digest:
            raise HudMeasurementError("WP-04 failure evidence did not persist")
        event_id = f"audit:wp04-live-failure:{reference.anchor_id}:{digest}"
        if self._ledger.get(event_id) is None:
            self._ledger.append_audit(
                AuditRecord(
                    audit_id=f"wp04_live_failure_{digest}",
                    subject_id=reference.anchor_id,
                    auditor="autodidact.wp04.live_hud_measurement.v1",
                    finding=f"Live HUD measurement attempt failed: {message}",
                    evidence=(
                        EvidenceRef(
                            uri=evidence_path.as_uri(),
                            sha256=f"sha256:{digest}",
                            note="Bounded WP-04 failure evidence",
                        ),
                    ),
                ),
                event_id=event_id,
            )
            if self._ledger_event_sync is not None:
                self._ledger_event_sync()
        with self._lock:
            self._errors.append(message)

    @staticmethod
    def _success_event_id(anchor_id: str) -> str:
        return f"audit:wp04-live-success:{anchor_id}"

    def _cancelled(self) -> bool:
        return self._stop.is_set() or bool(self._runtime_cancelled())

    def raise_if_failed(self) -> None:
        with self._lock:
            failure = self._terminal_failure
            thread = self._thread
        if failure is not None:
            raise HudMeasurementError(
                f"live WP-04 measurement worker failed: {failure}"
            ) from failure
        if thread is not None and not thread.is_alive() and not self._cancelled():
            raise HudMeasurementError("live WP-04 measurement worker stopped")

    @property
    def errors(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._errors)

    @property
    def successful_anchor_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._successful_anchor_ids))

    def stop(self, *, timeout_seconds: float = 180.0) -> None:
        self._stop.set()
        with self._lock:
            thread = self._thread
        if thread is None:
            return
        thread.join(timeout_seconds)
        if thread.is_alive():
            raise TimeoutError("live WP-04 measurement did not stop")


__all__ = [
    "HudMeasurementError",
    "RuntimeHudMeasurementService",
]
