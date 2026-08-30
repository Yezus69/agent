"""Independent verification for ledger-backed self-play receipts."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Protocol, TypeVar, cast

from autodidact.memory import Ledger, LedgerRecord


class LedgerReceiptError(RuntimeError):
    """A claimed ledger receipt is absent, altered, or has the wrong type."""


class LedgerReceiptSource(Protocol):
    """The minimal authority needed to locate durable ledger evidence."""

    @property
    def database_path(self) -> Path: ...


PayloadT = TypeVar("PayloadT")


def require_receipt_source(source: object) -> LedgerReceiptSource:
    """Reject in-memory append fakes at a public provenance boundary."""

    path = getattr(source, "database_path", None)
    if not isinstance(path, Path):
        raise TypeError("ledger must expose an on-disk database_path")
    return cast(LedgerReceiptSource, source)


def _existing_ledger_path(source: LedgerReceiptSource) -> Path:
    try:
        path = source.database_path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise LedgerReceiptError("ledger database does not exist") from exc
    if not path.is_file():
        raise LedgerReceiptError("ledger database_path is not a file")
    return path


@contextmanager
def open_verified_ledger(source: LedgerReceiptSource) -> Iterator[Ledger]:
    """Reopen and audit a ledger before trusting any supplied envelope.

    A separate connection is intentional: successful lookup proves that an
    append crossed the SQLite commit boundary instead of existing only in a
    collaborator's memory.  ``Ledger.verify_integrity`` additionally checks
    the complete append-only hash chain.
    """

    path = _existing_ledger_path(source)
    with Ledger(path) as reader:
        reader.verify_integrity()
        yield reader


def require_durable_receipt(
    reader: Ledger,
    receipt: object,
    *,
    kind: str,
    payload_type: type[PayloadT],
    expected_payload: PayloadT | None = None,
) -> tuple[LedgerRecord, PayloadT]:
    """Resolve one exact caller-held receipt through a verified ledger."""

    if type(receipt) is not LedgerRecord:
        raise TypeError("receipt must be a canonical LedgerRecord")
    stored = reader.get(receipt.event_id)
    if stored is None:
        raise LedgerReceiptError("receipt is not present in the durable ledger")
    if stored != receipt:
        raise LedgerReceiptError("receipt envelope does not match durable ledger data")
    return _require_record_payload(
        stored,
        kind=kind,
        payload_type=payload_type,
        expected_payload=expected_payload,
    )


def require_durable_event(
    reader: Ledger,
    event_id: str,
    *,
    kind: str,
    payload_type: type[PayloadT],
    expected_payload: PayloadT | None = None,
) -> tuple[LedgerRecord, PayloadT]:
    """Resolve a canonical event id through a verified ledger."""

    stored = reader.get(event_id)
    if stored is None:
        raise LedgerReceiptError(
            f"required {kind} event is not present in the durable ledger"
        )
    return _require_record_payload(
        stored,
        kind=kind,
        payload_type=payload_type,
        expected_payload=expected_payload,
    )


def _require_record_payload(
    record: LedgerRecord,
    *,
    kind: str,
    payload_type: type[PayloadT],
    expected_payload: PayloadT | None,
) -> tuple[LedgerRecord, PayloadT]:
    if record.kind != kind or type(record.payload) is not payload_type:
        raise LedgerReceiptError(f"receipt is not a {kind} ledger record")
    payload = cast(PayloadT, record.payload)
    if expected_payload is not None and payload != expected_payload:
        raise LedgerReceiptError(
            f"durable {kind} payload does not match the supplied value"
        )
    return record, payload


__all__ = ["LedgerReceiptError", "LedgerReceiptSource"]
