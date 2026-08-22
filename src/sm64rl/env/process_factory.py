"""Production native-process construction and durable boot identities."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from threading import Lock
from uuid import UUID, uuid4

from sm64rl.artifacts import (
    TELEMETRY_WIRE_TELEMV1,
    TELEMV1_BYTES,
    NativeArtifact,
    NativeArtifacts,
)
from sm64rl.backend2 import Sm64Process
from sm64rl.env.prefix import xxhash64


class BootLineageError(RuntimeError):
    """The durable boot-lineage ledger cannot mint another identity."""


def _require_uuidv4(value: object, *, name: str) -> UUID:
    if not isinstance(value, UUID):
        raise TypeError(f"{name} must be a UUID")
    if value.version != 4:
        raise ValueError(f"{name} must be a UUIDv4")
    return value


def derive_native_environment_seed(boot_lineage_id: UUID) -> int:
    """Derive the pinned native u32 seed from a lineage's 16 raw bytes."""

    lineage = _require_uuidv4(
        boot_lineage_id,
        name="boot_lineage_id",
    )
    return xxhash64(lineage.bytes, seed=0) & 0xFFFFFFFF


def _sync_directory(path: Path) -> None:
    """Persist a new ledger directory entry where directory fsync exists."""

    if os.name != "posix":
        return
    descriptor = os.open(
        path,
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
    )
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class BootLineageLedger:
    """Mint UUIDv4 lineages and fsync their canonical JSONL records."""

    _FIELDS = frozenset(
        {
            "boot_lineage_id",
            "generation",
            "instance_id",
            "parent_lineage_id",
        }
    )

    def __init__(
        self,
        path: str | Path,
        *,
        uuid_factory: Callable[[], UUID] = uuid4,
    ) -> None:
        if not callable(uuid_factory):
            raise TypeError("uuid_factory must be callable")
        self.path = Path(path)
        self.uuid_factory = uuid_factory
        self._lock = Lock()
        self._records: dict[
            tuple[int, int],
            tuple[UUID, UUID | None],
        ] = {}
        self._lineages: set[UUID] = set()
        self._halt_error: BootLineageError | None = None
        self._open()

    @staticmethod
    def _exact_nonnegative_int(value: object, *, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise BootLineageError(f"{name} must be an integer")
        if value < 0:
            raise BootLineageError(f"{name} cannot be negative")
        return value

    @staticmethod
    def _canonical_uuid(value: object, *, name: str) -> UUID:
        if not isinstance(value, str):
            raise BootLineageError(
                f"{name} must be a canonical UUID string"
            )
        try:
            parsed = UUID(value)
        except (ValueError, AttributeError) as error:
            raise BootLineageError(
                f"{name} must be a canonical UUID string"
            ) from error
        if parsed.version != 4 or str(parsed) != value:
            raise BootLineageError(
                f"{name} must be a canonical lowercase UUIDv4"
            )
        return parsed

    @classmethod
    def _canonical_parent(cls, value: object) -> UUID | None:
        if value == "":
            return None
        return cls._canonical_uuid(value, name="parent_lineage_id")

    def _validate_row(
        self,
        value: object,
        *,
        line_number: int,
    ) -> tuple[int, int, UUID, UUID | None]:
        if not isinstance(value, dict) or set(value) != self._FIELDS:
            raise BootLineageError(
                f"boot-lineage ledger line {line_number} has invalid fields"
            )
        instance_id = self._exact_nonnegative_int(
            value["instance_id"], name="instance_id"
        )
        generation = self._exact_nonnegative_int(
            value["generation"], name="generation"
        )
        lineage = self._canonical_uuid(
            value["boot_lineage_id"],
            name="boot_lineage_id",
        )
        parent = self._canonical_parent(value["parent_lineage_id"])
        return instance_id, generation, lineage, parent

    def _open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            return
        raw = self.path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            raise BootLineageError("boot-lineage ledger has a torn tail")
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError as error:
            raise BootLineageError(
                "boot-lineage ledger is not canonical ASCII JSONL"
            ) from error
        for line_number, line in enumerate(text.split("\n")[:-1], start=1):
            try:
                decoded = json.loads(line)
            except json.JSONDecodeError as error:
                raise BootLineageError(
                    f"boot-lineage ledger line {line_number} is invalid JSON"
                ) from error
            instance_id, generation, lineage, parent = self._validate_row(
                decoded, line_number=line_number
            )
            key = (instance_id, generation)
            if key in self._records:
                raise BootLineageError(
                    "boot-lineage ledger repeats an instance generation"
                )
            if lineage in self._lineages:
                raise BootLineageError("boot-lineage ledger reuses a UUID")
            canonical = self._encode(
                instance_id,
                generation,
                lineage,
                parent,
            )
            if canonical.decode("ascii").removesuffix("\n") != line:
                raise BootLineageError(
                    f"boot-lineage ledger line {line_number} is not canonical"
                )
            self._records[key] = (lineage, parent)
            self._lineages.add(lineage)

    @staticmethod
    def _encode(
        instance_id: int,
        generation: int,
        lineage: UUID,
        parent: UUID | None,
    ) -> bytes:
        return (
            json.dumps(
                {
                    "boot_lineage_id": str(lineage),
                    "generation": generation,
                    "instance_id": instance_id,
                    "parent_lineage_id": (
                        "" if parent is None else str(parent)
                    ),
                },
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\n"
        ).encode("ascii")

    def mint(
        self,
        instance_id: int,
        generation: int,
        *,
        parent_lineage_id: UUID | None = None,
    ) -> UUID:
        """Persist and return one fresh UUIDv4 for a native boot."""

        instance_id = self._exact_nonnegative_int(
            instance_id, name="instance_id"
        )
        generation = self._exact_nonnegative_int(
            generation, name="generation"
        )
        if parent_lineage_id is not None:
            try:
                parent_lineage_id = _require_uuidv4(
                    parent_lineage_id,
                    name="parent_lineage_id",
                )
            except (TypeError, ValueError) as error:
                raise BootLineageError(
                    "parent_lineage_id must be a UUIDv4 or None"
                ) from error
        key = (instance_id, generation)
        with self._lock:
            if self._halt_error is not None:
                raise self._halt_error
            if key in self._records:
                raise BootLineageError(
                    "a lineage was already minted for this instance generation"
                )
            try:
                lineage = _require_uuidv4(
                    self.uuid_factory(),
                    name="uuid_factory result",
                )
            except (TypeError, ValueError) as error:
                raise BootLineageError(
                    "uuid_factory must return a UUIDv4"
                ) from error
            if lineage in self._lineages:
                raise BootLineageError("uuid_factory reused a boot lineage")
            payload = self._encode(
                instance_id,
                generation,
                lineage,
                parent_lineage_id,
            )
            try:
                created = not self.path.exists()
                descriptor = os.open(
                    self.path,
                    os.O_APPEND
                    | os.O_CREAT
                    | os.O_WRONLY
                    | getattr(os, "O_BINARY", 0),
                    0o600,
                )
                try:
                    offset = os.lseek(descriptor, 0, os.SEEK_END)
                    try:
                        written = os.write(descriptor, payload)
                        if written != len(payload):
                            raise OSError(
                                "short boot-lineage ledger write")
                        os.fsync(descriptor)
                        if created:
                            _sync_directory(self.path.parent)
                    except OSError as write_error:
                        try:
                            os.ftruncate(descriptor, offset)
                            os.fsync(descriptor)
                            if created:
                                _sync_directory(self.path.parent)
                        except OSError as rollback_error:
                            halt = BootLineageError(
                                "boot-lineage persistence rollback failed; "
                                "minting is halted; append error: "
                                f"{type(write_error).__name__}: {write_error}"
                            )
                            self._halt_error = halt
                            raise halt from rollback_error
                        raise
                finally:
                    os.close(descriptor)
            except OSError as error:
                halt = BootLineageError(
                    "boot-lineage persistence failed; minting is halted"
                )
                self._halt_error = halt
                raise halt from error
            self._records[key] = (lineage, parent_lineage_id)
            self._lineages.add(lineage)
            return lineage

    @property
    def records(
        self,
    ) -> tuple[tuple[int, int, UUID, UUID | None], ...]:
        """Return ledger contents ordered by their instance-generation key."""

        with self._lock:
            snapshot = tuple(self._records.items())
        return tuple(
            (instance_id, generation, lineage, parent)
            for (
                (instance_id, generation),
                (lineage, parent),
            ) in sorted(snapshot)
        )


class ProductionSm64ProcessFactory:
    """Construct validated hidden pixel processes for a managed V5 batch."""

    def __init__(
        self,
        repo_root: str | Path,
        *,
        artifact_tag: str,
        connect_timeout_seconds: float,
    ) -> None:
        if not isinstance(artifact_tag, str) or not artifact_tag:
            raise ValueError("artifact_tag must be explicit")
        if (
            isinstance(connect_timeout_seconds, bool)
            or not isinstance(connect_timeout_seconds, (int, float))
            or connect_timeout_seconds <= 0
        ):
            raise ValueError("connect_timeout_seconds must be positive")
        self.repo_root = Path(repo_root)
        artifacts = NativeArtifacts.load(self.repo_root / "binaries")
        self.artifact: NativeArtifact = artifacts.require(
            artifact_tag,
            pixels=True,
            telemetry=TELEMETRY_WIRE_TELEMV1,
            telem_bytes=TELEMV1_BYTES,
            seed_handshake=True,
        )
        launcher = (
            artifacts.require_launcher("darwin")
            if sys.platform == "darwin"
            else None
        )
        self.launcher = launcher.path if launcher is not None else None
        self.launcher_sha256 = (
            launcher.sha256 if launcher is not None else None
        )
        self.connect_timeout_seconds = float(connect_timeout_seconds)

    def __call__(
        self,
        instance_id: int,
        generation: int,
        directory: Path,
        boot_lineage_id: UUID,
    ) -> Sm64Process:
        if isinstance(instance_id, bool) or not isinstance(instance_id, int):
            raise TypeError("instance_id must be an integer")
        if isinstance(generation, bool) or not isinstance(generation, int):
            raise TypeError("generation must be an integer")
        if instance_id < 0 or generation < 0:
            raise ValueError("instance_id and generation cannot be negative")
        environment_seed = derive_native_environment_seed(
            boot_lineage_id
        )
        return Sm64Process(
            Path(directory),
            executable=self.artifact.path,
            launcher=self.launcher,
            headless=True,
            visible=False,
            fast=True,
            connect_timeout=self.connect_timeout_seconds,
            keep_dir=True,
            allowed_commands=frozenset({"ACTFRAME"}),
            strict_pixels=True,
            pixels=True,
            exclusive=False,
            environment_seed=environment_seed,
            telemetry=True,
        )


__all__ = [
    "BootLineageError",
    "BootLineageLedger",
    "ProductionSm64ProcessFactory",
    "derive_native_environment_seed",
]
